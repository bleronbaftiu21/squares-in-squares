"""Structural move: take a donor packing of m > n squares, delete m - n squares, compress with SLP.

Deleting squares frees space that the (exact) SLP compression can turn into a smaller side, because
it moves every square jointly (rows / bands can slide into the hole). Candidates for deletion are
chosen so that the freed space is useful: squares touching the walls or in the tilted region, plus
random ones.
"""

from __future__ import annotations

import numpy as np

from sqpack.core.packing import Packing
from sqpack.polish.slp import slp_polish
from sqpack.search.lp_hopper import dilate
from sqpack.search.torch_engine import polish_to_packing


def deletion_candidates(p: Packing, k: int, rng: np.random.Generator) -> list[int]:
    q = p.canonical()
    side = q.side()
    e = 0.5 * (np.abs(np.cos(q.theta)) + np.abs(np.sin(q.theta)))
    wall = np.minimum.reduce([q.x - e, side - e - q.x, q.y - e, side - e - q.y])
    tilted = np.abs(np.sin(2 * q.theta)) > 1e-6
    order_wall = list(np.argsort(wall)[: k // 3])
    tilted_idx = np.nonzero(tilted)[0]
    pick_t = list(rng.choice(tilted_idx, size=min(k // 3, tilted_idx.size), replace=False)) if tilted_idx.size else []
    rest = list(rng.choice(q.n, size=k, replace=False))
    out: list[int] = []
    for i in order_wall + pick_t + rest:
        if int(i) not in out:
            out.append(int(i))
        if len(out) >= k:
            break
    return out


def delete_and_compress(donor: Packing, remove: list[int], slack: float = 2e-3, iters: int = 300,
                        radius: float = 4e-3) -> tuple[Packing | None, float]:
    q = donor.canonical()
    keep = np.setdiff1d(np.arange(q.n), np.array(remove, dtype=int))
    sub = Packing(q.x[keep], q.y[keep], q.theta[keep])
    side0 = q.side()
    # small dilation gives the contacts real clearance so SLP can move everything
    d = dilate(sub, side0, side0 + slack)
    rep = polish_to_packing(np.stack([d.x, d.y, d.theta], 1), side0 + slack)
    if rep is None:
        return None, float("inf")
    return slp_polish(rep, iters=iters, radius=radius)
