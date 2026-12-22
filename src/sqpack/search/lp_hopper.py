"""LP-based basin hopping: kick -> repair -> SLP descent.

Why: our soft-penalty torch relaxation is not precise enough for 1e-6-level local search (after a
kick it does not even return to the starting side). The top public pipelines use LP-based steps
with exact SAT kink handling. One trial:

1. kick a random neighbourhood (positions and angles) of the current best packing;
2. repair overlaps with the float64 L-BFGS polish at a slightly larger side (side0 + slack);
3. descend with sequential linear programming (``polish.slp``), which only accepts feasible steps.

The result is offered to the store (official certification) only if it beats the stored side.
"""

from __future__ import annotations

import numpy as np

from sqpack.core.packing import Packing
from sqpack.polish.slp import contact_forces, slp_polish
from sqpack.search.torch_engine import polish_to_packing


def kick(p: Packing, rng: np.random.Generator, radius_range=(1.5, 3.0), pos_sigma=0.05,
         ang_sigma=0.03) -> Packing:
    q = p.canonical()
    c = int(rng.integers(q.n))
    d2 = (q.x - q.x[c]) ** 2 + (q.y - q.y[c]) ** 2
    idx = np.nonzero(d2 <= rng.uniform(*radius_range) ** 2)[0]
    x, y, t = q.x.copy(), q.y.copy(), q.theta.copy()
    x[idx] += rng.normal(0, pos_sigma, idx.size)
    y[idx] += rng.normal(0, pos_sigma, idx.size)
    t[idx] += rng.normal(0, ang_sigma, idx.size)
    return Packing(x, y, t)


def dilate(p: Packing, side0: float, side1: float) -> Packing:
    """Scale centres about the box centre so the packing fits ``side1`` with real clearances.

    Needed because stored packings touch at ~1e-15: a squared penalty of that size gives
    L-BFGS no gradient, so the repair step would stop at once without fixing anything.
    """
    q = p.canonical()
    e = 0.5 * (np.abs(np.cos(q.theta)) + np.abs(np.sin(q.theta)))
    f = (side1 - 1.0) / (side0 - 1.0)  # keeps the wall extents (<=~0.71) inside the box
    c = side0 / 2.0
    x = side1 / 2.0 + (q.x - c) * f
    y = side1 / 2.0 + (q.y - c) * f
    x = np.clip(x, e, side1 - e)
    y = np.clip(y, e, side1 - e)
    return Packing(x, y, q.theta.copy())


def trial(p: Packing, side0: float, rng: np.random.Generator, slack: float = 1e-2,
          pos_sigma: float = 0.003, slp_iters: int = 400,
          verbose: bool = False) -> tuple[Packing | None, float]:
    k = kick(dilate(p, side0, side0 + slack), rng, pos_sigma=pos_sigma, ang_sigma=0.6 * pos_sigma)
    rep = polish_to_packing(np.stack([k.x, k.y, k.theta], 1), side0 + slack)
    if rep is None:
        return None, float("inf")
    q, side = slp_polish(rep, iters=slp_iters, radius=slack / 5, verbose=verbose)
    return q, side


def force_trial(p: Packing, side0: float, rng: np.random.Generator, slp_iters: int = 80,
                slacks=(2e-3, 5e-3, 1e-2), sigmas=(0.01, 0.03, 0.08), radius_range=(1.5, 3.5),
                ) -> tuple[Packing | None, float]:
    """Kick the disc around a square picked by contact force: those squares hold the side."""
    slack = float(rng.choice(slacks))
    sigma = float(rng.choice(sigmas))
    force = contact_forces(p.canonical())
    weights = force / force.sum() if force.sum() > 0 else None
    q = dilate(p, side0, side0 + slack)
    c = int(rng.choice(q.n, p=weights))
    idx = np.nonzero((q.x - q.x[c]) ** 2 + (q.y - q.y[c]) ** 2 <= rng.uniform(*radius_range) ** 2)[0]
    z = np.stack([q.x, q.y, q.theta], 1)
    z[idx] += rng.normal(0, sigma, (idx.size, 3))
    rep = polish_to_packing(z, side0 + slack)
    if rep is None:
        return None, float("inf")
    q, side = slp_polish(rep, iters=slp_iters, radius=slack / 4)
    if side < side0 + 1e-4:  # close enough to be worth finishing
        q, side = slp_polish(q, iters=300, radius=1e-5)
    return q, side
