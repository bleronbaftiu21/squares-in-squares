"""Corridor / gadget search: insert one extra square into a donor packing.

Most of the donor stays frozen. Only a "free" subset moves: the tilted squares (the band
corridor), the upright squares near them, and the squares near the top/right walls (where space
opens when the side grows). The free squares plus one extra square are optimised jointly with the
side length, starting from the donor's side:

    minimise  side + mu * penalty(free vs free, free vs frozen, free vs walls),   mu growing.

The frozen squares already fit inside the donor's side, so any side >= donor side keeps them valid.
If a walker reaches zero penalty, the full packing (frozen + free) is polished in float64 and
returned; the store certifies it.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from sqpack.core.packing import Packing
from sqpack.search.torch_engine import pair_penetration, polish_to_packing


def select_free(p: Packing, side: float, radius: float = 1.6, wall_band: float = 1.2) -> np.ndarray:
    """Boolean mask of squares allowed to move."""
    tilted = np.abs(np.mod(p.theta, math.pi / 2)) > 1e-9
    free = tilted.copy()
    if tilted.any():
        tx, ty = p.x[tilted], p.y[tilted]
        d2 = (p.x[:, None] - tx[None, :]) ** 2 + (p.y[:, None] - ty[None, :]) ** 2
        free |= d2.min(axis=1) <= radius**2
    free |= (p.x >= side - wall_band) | (p.y >= side - wall_band)
    return free


def _pairs(nf: int, frozen_xy: np.ndarray, init_xy: np.ndarray, reach: float):
    """Index pairs into the concatenated array [free (nf) | frozen (nz)]."""
    iu = np.triu_indices(nf, 1)
    pi = [iu[0]]
    pj = [iu[1]]
    if frozen_xy.shape[0]:
        d2 = ((init_xy[:, None, :] - frozen_xy[None, :, :]) ** 2).sum(-1)
        near = np.nonzero(d2.min(axis=0) <= reach**2)[0]
        fi, zj = np.meshgrid(np.arange(nf), near, indexing="ij")
        pi.append(fi.ravel())
        pj.append(nf + zj.ravel())
    return np.concatenate(pi), np.concatenate(pj)


def insert_one(donor: Packing, walkers: int = 64, noise: float = 0.15, steps_per_mu: int = 500,
               mus=(10, 100, 1e3, 1e4, 1e5, 1e6), lr: float = 0.01, seed: int = 0,
               free_mask: np.ndarray | None = None, polish_top: int = 4,
               device: str = "cpu") -> Packing | None:
    """Try to pack donor.n + 1 squares at a side as close as possible to the donor's side."""
    q = donor.canonical()
    side0 = q.side()
    mask = select_free(q, side0) if free_mask is None else free_mask
    free = q.subset(mask)
    frozen = q.subset(~mask)
    nf = free.n + 1
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    dt = torch.float64

    base = torch.tensor(np.stack([free.x, free.y, free.theta], 1), dtype=dt, device=dev)
    z = base.unsqueeze(0).repeat(walkers, 1, 1)
    z += noise * torch.randn(z.shape, generator=gen, dtype=dt, device=dev)
    # Extra square: random point inside the bounding box of the free squares, random angle.
    lo = torch.tensor([free.x.min(), free.y.min()], dtype=dt, device=dev)
    hi = torch.tensor([free.x.max(), free.y.max()], dtype=dt, device=dev)
    extra = torch.empty((walkers, 1, 3), dtype=dt, device=dev)
    extra[..., :2] = lo + (hi - lo) * torch.rand((walkers, 1, 2), generator=gen, dtype=dt, device=dev)
    extra[..., 2] = torch.rand((walkers, 1), generator=gen, dtype=dt, device=dev) * (math.pi / 2)
    z = torch.cat([z, extra], dim=1)

    frozen_t = torch.tensor(np.stack([frozen.x, frozen.y, frozen.theta], 1), dtype=dt, device=dev)
    init_xy = np.stack([free.x, free.y], 1)
    init_xy = np.vstack([init_xy, init_xy.mean(0, keepdims=True)])
    pi, pj = _pairs(nf, np.stack([frozen.x, frozen.y], 1), init_xy, reach=3.0 + 4 * noise)
    pi_t, pj_t = torch.tensor(pi, device=dev), torch.tensor(pj, device=dev)

    fz = frozen_t.unsqueeze(0).expand(walkers, -1, -1)
    fzc, fzs = torch.cos(fz[..., 2]), torch.sin(fz[..., 2])

    def penalty(zf, side):
        x = torch.cat([zf[..., 0], fz[..., 0]], 1)
        y = torch.cat([zf[..., 1], fz[..., 1]], 1)
        c = torch.cat([torch.cos(zf[..., 2]), fzc], 1)
        s = torch.cat([torch.sin(zf[..., 2]), fzs], 1)
        pen = torch.relu(pair_penetration(x, y, c, s, pi_t, pj_t))
        e = 0.5 * (torch.cos(zf[..., 2]).abs() + torch.sin(zf[..., 2]).abs())
        sd = side.reshape(-1, 1)
        wall = torch.relu(torch.cat([e - zf[..., 0], zf[..., 0] + e - sd, e - zf[..., 1], zf[..., 1] + e - sd], 1))
        return (pen**2).sum(1) + (wall**2).sum(1), torch.maximum(pen.amax(1), wall.amax(1))

    z = z.requires_grad_(True)
    side = torch.full((walkers,), side0, dtype=dt, device=dev, requires_grad=True)
    for mu in mus:
        opt = torch.optim.Adam([{"params": [z], "lr": lr}, {"params": [side], "lr": lr * 0.3}])
        for _ in range(steps_per_mu):
            opt.zero_grad(set_to_none=True)
            loss, _ = penalty(z, side)
            (side + mu * loss).sum().backward()
            opt.step()
            with torch.no_grad():
                side.clamp_(min=side0)  # frozen squares need at least the donor's side
        lr *= 0.6
    with torch.no_grad():
        _, maxv = penalty(z, side)
    order = torch.argsort(side + 1e3 * maxv)
    zf_np = z.detach().cpu().numpy()
    side = side.detach().cpu()
    frozen_np = np.stack([frozen.x, frozen.y, frozen.theta], 1)
    for k in order[:polish_top].tolist():
        full = np.vstack([zf_np[k], frozen_np])
        p = polish_to_packing(full, float(side.detach()[k]))
        if p is not None:
            p.meta = {"source": f"corridor_insert(donor_n={donor.n},seed={seed})"}
            return p
    return None
