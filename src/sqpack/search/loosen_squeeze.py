"""Loosen-then-squeeze: escape a rigid packing by a large global perturbation at a larger side.

1. dilate the packing to side L + delta (real clearances everywhere);
2. perturb every square (positions and angles) with noise sigma, in a batch of walkers;
3. joint continuation (torch): minimise side + mu * overlap with growing mu, so the box shrinks
   while the squares find a new arrangement (topology may change);
4. the best walkers are repaired to exact feasibility (float64 L-BFGS) and squeezed with the exact
   SLP (polish/slp.py). Results are offered to the store, which certifies them.
"""

from __future__ import annotations

import numpy as np
import torch

from sqpack.core.packing import Packing
from sqpack.polish.slp import slp_polish
from sqpack.search.lp_hopper import dilate
from sqpack.search.torch_engine import PackingSearch, joint_minimize, polish_to_packing


def loosen_squeeze(p: Packing, side0: float, delta: float, sigma: float, walkers: int = 16,
                   seed: int = 0, keep: int = 3, slp_iters: int = 120):
    torch.set_default_dtype(torch.float64)
    gen = torch.Generator().manual_seed(seed)
    loose = dilate(p, side0, side0 + delta)
    eng = PackingSearch(p.n, device="cpu", dtype=torch.float64)
    z0 = eng.from_packing(loose, walkers, sigma, gen)
    z, sides, max_v = joint_minimize(eng, z0, side0 + delta, steps_per_mu=400, lr=0.01)
    order = torch.argsort(sides + 1e3 * max_v).tolist()
    results = []
    for b in order[:keep]:
        zc = z[b].numpy()
        s_b = float(sides[b])
        rep = None
        for bump in (1e-4, 1e-3, 5e-3):
            rep = polish_to_packing(zc, s_b + bump)
            if rep is not None:
                break
        if rep is None:
            results.append((None, float("inf"), s_b))
            continue
        q, side = slp_polish(rep, iters=slp_iters, radius=2e-3)
        results.append((q, side, s_b))
    # stage 2: finish the squeeze of the best candidate
    best = min((r for r in results if r[0] is not None), key=lambda r: r[1], default=None)
    if best is not None:
        q2, side2 = slp_polish(best[0], iters=4 * slp_iters, radius=5e-4)
        results.append((q2, side2, -1.0))
        # finish: shrinking trust radii (the squeeze converges slowly near contact)
        for r in (1e-4, 2e-5, 4e-6, 1e-6):
            q3, side3 = slp_polish(q2, iters=slp_iters, radius=r)
            if side3 < side2:
                q2, side2 = q3, side3
        results.append((q2, side2, -2.0))
    return results
