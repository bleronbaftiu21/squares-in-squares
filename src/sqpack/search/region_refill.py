"""Region refill search: cut a disc out of a packing, re-place its squares at random, repair on GPU.

One round for packing p in [0, S]^2 (S = stored side + slack):

1. choose a disc (centre c, radius R); its k squares become free, all others stay fixed;
2. W walkers each place the k free squares uniformly at random in the disc with random angles;
3. batched Adam on the free squares only (pairs with at least one free square, walls), with a
   shrinking learning rate, until the walker is overlap-free with clearance ``margin``;
4. feasible walkers are ranked by how far a short joint (all squares, float32) side minimisation
   can push them; the best ones go to the exact float64 repair + SLP descent on the CPU.

Unlike the small kicks of ``lp_hopper`` this changes the local structure (which squares are
tilted, how a band crosses the region), which is what the frontier packings differ by.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from sqpack.core.packing import Packing
from sqpack.search.torch_engine import PackingSearch, joint_minimize, pair_penetration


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
    pi, pj = _free_pairs(n, free, device)
    zf = z[:, free_t, :].clone().requires_grad_(True)
    opt = torch.optim.Adam([zf], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 1e-3)
    zfix = z.detach()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        zz = zfix.index_copy(1, free_t, zf)
        loss, _ = _loss(zz, side, margin, pi, pj, free_t)
        loss.sum().backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        zz = zfix.index_copy(1, free_t, zf.detach())
        _, mv = _loss(zz, side, 0.0, pi, pj, free_t)
    return zz, mv <= 0, free


def rank_feasible(z: torch.Tensor, ok: torch.Tensor, side: float, steps: int = 150):
    """Short joint side minimisation (float32) of the feasible walkers; returns (indices, sides)."""
    idx = torch.nonzero(ok).flatten()
    if idx.numel() == 0:
        return idx, torch.empty(0)
    eng = PackingSearch(z.shape[1], str(z.device), z.dtype)
    _, sides, _ = joint_minimize(eng, z[idx], side, mus=(1e3, 1e4, 1e5), steps_per_mu=steps, lr=2e-3)
    order = torch.argsort(sides)
    return idx[order], sides[order]
