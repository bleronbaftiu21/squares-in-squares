"""Band re-optimisation with rigid corner groups (deforming Goebel-type packings).

A band packing consists of upright squares on four corner lattices (BL, TR, TL, BR) and a band
of tilted squares. When the side changes from L0 to L, each corner group can translate rigidly
with its corner:

    BL: (0, 0)    TR: (d, d)    TL: (0, d)    BR: (d, 0)      with d = L - L0,

so the groups stay perfectly packed and inside the walls. Only the band squares (and upright
squares close to them) are free variables. We minimise  L + mu * penalty  jointly over the free
squares and L, with mu growing. Removing one band square lets L shrink; adding one lets the band
grow by the smallest possible amount. The full packing is then polished in float64 and certified.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from sqpack.core.packing import Packing
from sqpack.search.torch_engine import pair_penetration, polish_to_packing

GROUP_SHIFT = {"BL": (0.0, 0.0), "TR": (1.0, 1.0), "TL": (0.0, 1.0), "BR": (1.0, 0.0)}


def classify(p: Packing, side: float, gap: float = 1e-12, free_radius: float = 1.3) -> np.ndarray:
    """Label every square 'F' (free), 'BL', 'TR', 'TL' or 'BR' (rigid corner groups)."""
    step = 1.0 + gap
    tilted = np.abs(np.mod(p.theta, math.pi / 2)) > 1e-9
    labels = np.full(p.n, "F", dtype=object)

    def on_lattice(v: np.ndarray) -> np.ndarray:
        k = np.round((v - 0.5) / step)
        return (np.abs(v - 0.5 - k * step) < 1e-7) & (k >= 0)

    lx, rx = on_lattice(p.x), on_lattice(side - p.x)
    ly, ty = on_lattice(p.y), on_lattice(side - p.y)
    for name, mask in (("BL", lx & ly), ("TR", rx & ty), ("TL", lx & ty), ("BR", rx & ly)):
        labels[(labels == "F") & mask & ~tilted] = name
    # Upright squares close to the band are freed too, so band ends can rearrange.
    if tilted.any():
        tx, ty_ = p.x[tilted], p.y[tilted]
        d2 = (p.x[:, None] - tx[None, :]) ** 2 + (p.y[:, None] - ty_[None, :]) ** 2
        labels[d2.min(axis=1) <= free_radius**2] = "F"
    labels[tilted] = "F"
    return labels


def reoptimise(p: Packing, side0: float, labels: np.ndarray, extra: int = 0, drop: list[int] | None = None,
               walkers: int = 32, noise: float = 0.05, steps_per_mu: int = 400,
               mus=(10, 100, 1e3, 1e4, 1e5, 1e6), lr: float = 0.01, seed: int = 0,
               polish_top: int = 4, debug: bool = False) -> Packing | None:
    """Re-optimise the free squares and the side with rigid corner groups.

    ``drop``: indices of squares to remove (they must be free); ``extra``: squares to add (placed
    randomly near the free squares). Returns a polished Packing (not yet certified) or None.
    """
    keep = np.ones(p.n, dtype=bool)
    if drop:
        keep[drop] = False
    q = p.subset(keep)
    lab = labels[keep]
    free = lab == "F"
    dt = torch.float64
    gen = torch.Generator().manual_seed(seed)

    fz = np.stack([q.x[free], q.y[free], q.theta[free]], 1)
    gz = np.stack([q.x[~free], q.y[~free], q.theta[~free]], 1)
    gshift = np.array([GROUP_SHIFT[g] for g in lab[~free]], dtype=np.float64).reshape(-1, 2)
    nf0 = fz.shape[0]

    z = torch.tensor(fz, dtype=dt).unsqueeze(0).repeat(walkers, 1, 1)
    z += noise * torch.randn(z.shape, generator=gen, dtype=dt)
    if extra:
        lo, hi = fz[:, :2].min(0), fz[:, :2].max(0)
        ex = torch.empty((walkers, extra, 3), dtype=dt)
        ex[..., :2] = torch.tensor(lo) + torch.tensor(hi - lo) * torch.rand((walkers, extra, 2), generator=gen,
                                                                           dtype=dt)
        ex[..., 2] = torch.rand((walkers, extra), generator=gen, dtype=dt) * (math.pi / 4) + math.pi / 8
        z = torch.cat([z, ex], 1)
    nf = nf0 + extra

    g_pos = torch.tensor(gz, dtype=dt)
    g_sh = torch.tensor(gshift, dtype=dt)
    ng = g_pos.shape[0]

    # Pairs: free-free, free-group (near), group-group across different groups (near).
    allxy = np.vstack([fz[:, :2], np.repeat(fz[:, :2].mean(0, keepdims=True), extra, 0), gz[:, :2]])
    d2 = ((allxy[:, None, :] - allxy[None, :, :]) ** 2).sum(-1)
    glab = np.concatenate([np.array(["F"] * nf, dtype=object), lab[~free]])
    ii, jj = np.triu_indices(nf + ng, 1)
    near = d2[ii, jj] <= (4.0 + 10 * noise) ** 2
    is_free = np.arange(nf + ng) < nf
    relevant = is_free[ii] | is_free[jj] | (glab[ii] != glab[jj])
    sel = (relevant & (near | is_free[ii] & is_free[jj]))
    pi_t = torch.tensor(ii[sel])
    pj_t = torch.tensor(jj[sel])

    def assemble(zf, side):
        d = (side - side0).reshape(-1, 1, 1)
        gp = g_pos.unsqueeze(0).expand(zf.shape[0], -1, -1).clone()
        gp = torch.cat([gp[..., :2] + d * g_sh.unsqueeze(0), gp[..., 2:]], -1)
        return torch.cat([zf, gp], 1)

    def penalty(zf, side):
        allz = assemble(zf, side)
        x, y, t = allz[..., 0], allz[..., 1], allz[..., 2]
        c, s = torch.cos(t), torch.sin(t)
        pen = torch.relu(pair_penetration(x, y, c, s, pi_t, pj_t))
        e = 0.5 * (c.abs() + s.abs())
        sd = side.reshape(-1, 1)
        wall = torch.relu(torch.cat([e - x, x + e - sd, e - y, y + e - sd], 1))
        return (pen**2).sum(1) + (wall**2).sum(1), torch.maximum(pen.amax(1), wall.amax(1))

    z = z.requires_grad_(True)
    side = torch.full((walkers,), side0 + (0.02 if extra else 0.0), dtype=dt, requires_grad=True)
    for mu in mus:
        opt = torch.optim.Adam([{"params": [z], "lr": lr}, {"params": [side], "lr": lr * 0.2}])
        for _ in range(steps_per_mu):
            opt.zero_grad(set_to_none=True)
            loss, _ = penalty(z, side)
            (side + mu * loss).sum().backward()
            opt.step()
        lr *= 0.6
    with torch.no_grad():
        _, maxv = penalty(z, side)
        full = assemble(z, side).numpy()
    sides = side.detach().numpy()
    order = np.argsort(sides + 1e3 * maxv.numpy())
    if debug:
        for k in order[:6]:
            print(f"    walker {k}: side={sides[k]:.6f} max_violation={float(maxv[k]):.2e}")
    for k in order[:polish_top]:
        out = polish_to_packing(full[k], float(sides[k]))
        if out is not None:
            out.meta = {"source": f"rigid_groups(base_n={p.n},drop={len(drop or [])},extra={extra},seed={seed})"}
            return out
    return None
