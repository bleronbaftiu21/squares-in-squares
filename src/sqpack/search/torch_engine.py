"""Batched penalty optimisation for unit-square packings (PyTorch, CPU or CUDA).

Closed-form SAT for two unit squares
------------------------------------
For squares i, j with centre offset d = c_j - c_i and relative angle D = theta_j - theta_i, the
projection overlap along any of the four candidate axes a (two edge normals of each square) is

    overlap_a = s - |d . a|,        s = 0.5 * (1 + |cos D| + |sin D|),

because a unit square has half-width 0.5 along its own normals and 0.5(|cos D| + |sin D|) along
the other square's normals. The squares are disjoint iff some axis separates them, so

    penetration(i, j) = s - max_a |d . a|       (> 0  <=>  interiors overlap).

Wall constraint: a square's half-extent along x and y is e = 0.5(|cos theta| + |sin theta|), so
it lies in [0, L]^2 iff e <= x <= L - e and e <= y <= L - e.

Loss (per walker) = sum_pairs relu(penetration + margin)^2 + sum_walls relu(violation + margin)^2.
A walker with loss exactly 0 is feasible with clearance >= margin.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from sqpack.core.packing import Packing


def _pair_index(n: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    iu = torch.triu_indices(n, n, offset=1, device=device)
    return iu[0], iu[1]


def pair_penetration(x, y, c, s, pi_idx, pj_idx):
    """Closed-form penetration for all listed pairs (> 0 means the interiors overlap).

    Equals the official SAT minimum overlap whenever no projection interval contains the other
    (shallow contact); for deep overlaps it keeps growing instead of saturating, which gives the
    optimiser a useful gradient. The sign always agrees with SAT.
    """
    dx = x[:, pj_idx] - x[:, pi_idx]
    dy = y[:, pj_idx] - y[:, pi_idx]
    ci, si = c[:, pi_idx], s[:, pi_idx]
    cj, sj = c[:, pj_idx], s[:, pj_idx]
    cos_d = ci * cj + si * sj
    sin_d = ci * sj - si * cj
    half = 0.5 * (1.0 + cos_d.abs() + sin_d.abs())
    p1 = (dx * ci + dy * si).abs()
    p2 = (-dx * si + dy * ci).abs()
    p3 = (dx * cj + dy * sj).abs()
    p4 = (-dx * sj + dy * cj).abs()
    return half - torch.maximum(torch.maximum(p1, p2), torch.maximum(p3, p4))


def penalties(z: torch.Tensor, side: torch.Tensor | float, margin: float, pi_idx, pj_idx):
    """Per-walker loss and maximum violation. z: [B, n, 3] = (x, y, theta)."""
    x, y, t = z[..., 0], z[..., 1], z[..., 2]
    c, s = torch.cos(t), torch.sin(t)
    pen = pair_penetration(x, y, c, s, pi_idx, pj_idx)
    pair_v = torch.relu(pen + margin)

    # Walls
    e = 0.5 * (c.abs() + s.abs())
    if not torch.is_tensor(side):
        side = torch.as_tensor(side, dtype=z.dtype, device=z.device)
    side = side.reshape(-1, 1) if side.ndim else side
    wall = torch.cat([e - x, x + e - side, e - y, y + e - side], dim=1)
    wall_v = torch.relu(wall + margin)

    loss = (pair_v ** 2).sum(dim=1) + (wall_v ** 2).sum(dim=1)
    max_v = torch.maximum(pair_v.amax(dim=1), wall_v.amax(dim=1))
    return loss, max_v


@dataclass
class SearchConfig:
    walkers: int = 64
    steps: int = 1500  # Adam steps per side level
    lr: float = 0.02
    margin: float = 1e-7  # clearance used during search
    shrink: float = 0.02  # initial side decrement
    min_shrink: float = 2e-5
    noise: float = 0.05  # jitter applied when respawning failed walkers
    seed: int = 0


class PackingSearch:
    """Compress n unit squares into the smallest square with a population of walkers."""

    def __init__(self, n: int, device: str = "cpu", dtype=torch.float32):
        self.n = n
        self.device = torch.device(device)
        self.dtype = dtype
        self.pi, self.pj = _pair_index(n, self.device)

    # ------------------------------------------------------------- init
    def random_init(self, side: float, walkers: int, gen: torch.Generator) -> torch.Tensor:
        z = torch.rand((walkers, self.n, 3), generator=gen, device=self.device, dtype=self.dtype)
        z[..., :2] = 0.5 + z[..., :2] * (side - 1.0)
        z[..., 2] = z[..., 2] * (math.pi / 2)
        return z

    def from_packing(self, p: Packing, walkers: int, noise: float, gen: torch.Generator) -> torch.Tensor:
        q = p.canonical()
        base = torch.tensor(np.stack([q.x, q.y, q.theta], axis=1), dtype=self.dtype, device=self.device)
        z = base.unsqueeze(0).repeat(walkers, 1, 1)
        if walkers > 1:
            z[1:] += noise * torch.randn(z[1:].shape, generator=gen, device=self.device, dtype=self.dtype)
        return z

    # ------------------------------------------------------------- relax
    def relax(self, z: torch.Tensor, side: float, margin: float, steps: int, lr: float):
        z = z.clone().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.01)
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            loss, max_v = penalties(z, side, margin, self.pi, self.pj)
            if bool((max_v == 0).any()) and step > steps // 4:
                break
            loss.sum().backward()
            opt.step()
            sched.step()
        with torch.no_grad():
            loss, max_v = penalties(z, side, margin, self.pi, self.pj)
        return z.detach(), loss, max_v

    # ------------------------------------------------------------- compress
    def compress(self, side_start: float, cfg: SearchConfig, init: torch.Tensor | None = None,
                 verbose: bool = False) -> tuple[float, np.ndarray | None]:
        """Shrink the side while at least one walker stays feasible.

        Returns (best feasible side, its configuration [n, 3]) or (inf, None).
        """
        gen = torch.Generator(device=self.device).manual_seed(cfg.seed)
        side = side_start
        z = init if init is not None else self.random_init(side, cfg.walkers, gen)
        best_side, best_z = math.inf, None
        shrink = cfg.shrink
        while shrink >= cfg.min_shrink:
            z, loss, max_v = self.relax(z, side, cfg.margin, cfg.steps, cfg.lr)
            ok = max_v == 0
            if bool(ok.any()):
                k = int(torch.nonzero(ok)[0])
                best_side, best_z = side, z[k].cpu().numpy().astype(np.float64)
                if verbose:
                    print(f"    feasible at {side:.6f} ({int(ok.sum())}/{len(ok)} walkers)")
                # Respawn failed walkers from feasible ones, then shrink everyone.
                src = torch.nonzero(ok).flatten()
                fail = torch.nonzero(~ok).flatten()
                if fail.numel():
                    pick = src[torch.randint(len(src), (fail.numel(),), generator=gen, device=self.device)]
                    z[fail] = z[pick] + cfg.noise * torch.randn(z[fail].shape, generator=gen,
                                                                device=self.device, dtype=self.dtype)
                new_side = side - shrink
                z[..., :2] *= new_side / side
                side = new_side
            else:
                if best_z is None:
                    return math.inf, None  # never feasible from this start
                # Back off: restart from the best feasible state at a smaller decrement.
                shrink /= 2.0
                side = best_side - shrink
                base = torch.tensor(best_z, dtype=self.dtype, device=self.device)
                z = base.unsqueeze(0).repeat(cfg.walkers, 1, 1)
                z[1:] += cfg.noise * shrink * 10 * torch.randn(z[1:].shape, generator=gen,
                                                              device=self.device, dtype=self.dtype)
                z[..., :2] *= side / best_side
        return best_side, best_z


def polish_to_packing(zc: np.ndarray, side: float, gap: float = 1e-11, steps: int = 1000) -> Packing | None:
    """Float64 polish: make the configuration feasible with clearance ``gap`` inside ``side``.

    Increases the side by tiny steps if needed. Returns a Packing or None.
    """
    n = zc.shape[0]
    pi, pj = _pair_index(n, "cpu")
    z0 = torch.tensor(zc, dtype=torch.float64).unsqueeze(0)
    for bump in (0.0, 1e-8, 1e-6):
        s = side + bump
        z = z0.clone().requires_grad_(True)
        opt = torch.optim.LBFGS([z], lr=1.0, max_iter=steps, tolerance_grad=0, tolerance_change=0,
                                line_search_fn="strong_wolfe")

        def closure(opt=opt, z=z, s=s):
            opt.zero_grad()
            loss, _ = penalties(z, s, 2 * gap, pi, pj)
            loss.sum().backward()
            return loss.sum()

        try:
            opt.step(closure)
        except (RuntimeError, ValueError):  # numerical failure: try the next bump
            continue
        with torch.no_grad():
            _, max_v = penalties(z, s, 2 * gap, pi, pj)
        if float(max_v.max()) == 0.0:
            arr = z.detach()[0].numpy()
            return Packing(arr[:, 0], arr[:, 1], arr[:, 2], {"source": "torch_search", "side": s})
    return None


def joint_minimize(eng: PackingSearch, z: torch.Tensor, side0: float, mus=(10, 100, 1e3, 1e4, 1e5, 1e6),
                   steps_per_mu: int = 600, lr: float = 0.01, margin: float = 0.0):
    """Continuation: minimise side_b + mu * penalty_b jointly over (z_b, side_b) with growing mu.

    Each walker b owns its own side. Small mu lets squares overlap while the box shrinks; large mu
    pushes the configuration back to feasibility at (almost) the smallest side it reached.
    Returns (z, sides, max_violation) per walker.
    """
    z = z.clone().requires_grad_(True)
    side = torch.full((z.shape[0],), float(side0), dtype=z.dtype, device=z.device, requires_grad=True)
    for mu in mus:
        opt = torch.optim.Adam([{"params": [z], "lr": lr}, {"params": [side], "lr": lr * 0.5}])
        for _ in range(steps_per_mu):
            opt.zero_grad(set_to_none=True)
            loss, _ = penalties(z, side, margin, eng.pi, eng.pj)
            (side + mu * loss).sum().backward()
            opt.step()
        lr *= 0.6
    with torch.no_grad():
        _, max_v = penalties(z, side, margin, eng.pi, eng.pj)
    return z.detach(), side.detach(), max_v
