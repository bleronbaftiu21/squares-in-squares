"""Region refill search: cut a disc out of a packing, re-place its squares at random, repair on GPU.

One round for packing p in [0, S]^2 (S = stored side + slack):

1. choose a disc (centre c, radius R); its k squares become free, all others stay fixed;
2. W walkers each place the k free squares uniformly at random in the disc with random angles;
3. batched Adam on the free squares only (pairs with at least one free square, walls), with a
   shrinking learning rate, until the walker is overlap-free with clearance ``margin``;
4. feasible walkers whose arrangement differs from the original (``novel``) go to the exact float64
   repair + SLP descent on the CPU.

Unlike the small kicks of ``lp_hopper`` this changes the local structure (which squares are
tilted, how a band crosses the region), which is what the frontier packings differ by.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from sqpack.core.packing import Packing
from sqpack.search.torch_engine import pair_penetration


def _free_pairs(n: int, free: np.ndarray, device):
    """Pairs (i, j), i < j, with at least one free square."""
    is_free = np.zeros(n, bool)
    is_free[free] = True
    iu = np.triu_indices(n, 1)
    keep = is_free[iu[0]] | is_free[iu[1]]
    return (torch.as_tensor(iu[0][keep], device=device), torch.as_tensor(iu[1][keep], device=device))


def _loss(z, side, margin, pi, pj, free_t):
    x, y, t = z[..., 0], z[..., 1], z[..., 2]
    c, s = torch.cos(t), torch.sin(t)
    pv = torch.relu(pair_penetration(x, y, c, s, pi, pj) + margin)
    xf, yf, cf, sf = x[:, free_t], y[:, free_t], c[:, free_t], s[:, free_t]
    e = 0.5 * (cf.abs() + sf.abs())
    wv = torch.relu(torch.cat([e - xf, xf + e - side, e - yf, yf + e - side], 1) + margin)
    return (pv ** 2).sum(1) + (wv ** 2).sum(1), torch.maximum(pv.amax(1), wv.amax(1))


def refill(p: Packing, side: float, centre, radius: float, walkers: int, gen: torch.Generator,
           device: str = "cpu", steps: int = 1500, lr: float = 0.05, margin: float = 1e-6):
    """Return (z [W, n, 3] float32, feasible mask [W], free indices)."""
    q = p.canonical()
    n = q.n
    d2 = (q.x - centre[0]) ** 2 + (q.y - centre[1]) ** 2
    free = np.nonzero(d2 <= radius * radius)[0]
    dt = torch.float32
    base = torch.tensor(np.stack([q.x, q.y, q.theta], 1), dtype=dt, device=device)
    z = base.unsqueeze(0).repeat(walkers, 1, 1)
    k = free.size
    if k == 0:
        return z, torch.zeros(walkers, dtype=torch.bool, device=device), free
    free_t = torch.as_tensor(free, device=device)
    # uniform in the disc (clipped to the box), random angle in [0, pi/2)
    r = radius * torch.sqrt(torch.rand((walkers, k), generator=gen, device=device))
    a = 2 * math.pi * torch.rand((walkers, k), generator=gen, device=device)
    px = (centre[0] + r * torch.cos(a)).clamp(0.5, side - 0.5)
    py = (centre[1] + r * torch.sin(a)).clamp(0.5, side - 0.5)
    th = (math.pi / 2) * torch.rand((walkers, k), generator=gen, device=device)
    z[:, free_t, 0], z[:, free_t, 1], z[:, free_t, 2] = px, py, th
    # Only squares that a free one can reach matter: free squares are kept within ``reach`` of the
    # disc, so fixed squares further out than reach + sqrt(2) are never touched.
    reach = 0.5
    near = np.nonzero(d2 <= (radius + reach + 1.5) ** 2)[0]
    near_t = torch.as_tensor(near, device=device)
    loc = {int(v): a for a, v in enumerate(near)}
    free_l = torch.as_tensor([loc[int(v)] for v in free], device=device)
    pi, pj = _free_pairs(near.size, free_l.cpu().numpy(), device)
    zfix = z[:, near_t, :].clone()
    zf = z[:, free_t, :].clone().requires_grad_(True)
    cxy = torch.tensor(centre, dtype=dt, device=device)
    opt = torch.optim.Adam([zf], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 1e-3)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss, _ = _loss(zfix.index_copy(1, free_l, zf), side, margin, pi, pj, free_l)
        out = torch.relu((zf[..., :2] - cxy).norm(dim=-1) - radius - reach)
        (loss.sum() + (out ** 2).sum()).backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        _, mv = _loss(zfix.index_copy(1, free_l, zf.detach()), side, 0.0, pi, pj, free_l)
        out = ((zf[..., :2] - cxy).norm(dim=-1) - radius - reach).amax(1)
        z[:, free_t, :] = zf.detach()
    return z, (mv <= 2e-6) & (out <= 1e-3), free


def novel(z: torch.Tensor, ok: torch.Tensor, free, orig: np.ndarray, tol: float = 0.08) -> list[int]:
    """Feasible walkers whose refilled squares differ from ``orig`` and from each other.

    Compared as sets: order does not matter and angles count modulo 90 degrees.
    """
    ref = [orig[free]]
    out = []
    zc = z[:, torch.as_tensor(free, device=z.device), :].cpu().numpy()
    for w in torch.nonzero(ok).flatten().tolist():
        a = zc[w]
        new = True
        for b in ref:
            d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
            t = np.abs(np.mod(a[:, None, 2] - b[None, :, 2] + math.pi / 4, math.pi / 2) - math.pi / 4)
            if np.maximum(d, t).min(1).max() < tol:
                new = False
                break
        if new:
            ref.append(a)
            out.append(w)
    return out
