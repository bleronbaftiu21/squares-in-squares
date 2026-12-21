"""SLP polish: the LP step must respect its own linearised constraints, and a dilated packing must
recompress close to its start (regression for the unscaled HiGHS tolerance bug, 2026-12-07)."""

import numpy as np

from sqpack.construct.basic import grid
from sqpack.core import geometry
from sqpack.core.packing import Packing
from sqpack.polish.slp import slp_polish, slp_step
from sqpack.search.lp_hopper import dilate


def _worst_overlap(p: Packing) -> float:
    c = p.corners()
    pairs = geometry.candidate_pairs(c, pad=1e-9)
    return float(geometry.pair_min_overlap(c, p.theta, pairs).max()) if pairs.shape[0] else -1.0


def test_dilated_grid_recompresses():
    p = grid(16)  # side 4, KKT-tight
    q = dilate(p, 4.0, 4.05)
    assert abs(q.side() - 4.05) < 1e-9
    r, side = slp_polish(q, iters=200, radius=1e-2)
    assert side < 4.0 + 1e-6
    assert _worst_overlap(r) < 0


def test_step_keeps_feasibility_small_radius():
    rng = np.random.default_rng(0)
    p = dilate(grid(9), 3.0, 3.02)
    p = Packing(p.x, p.y, p.theta + rng.normal(0, 1e-3, p.n))
    step = slp_step(p.canonical(), p.canonical().side(), 1e-4, min_gap=8e-8)
    assert step is not None
    dz, dl = step
    assert dl < 0
    q = Packing(p.x + dz[:, 0], p.y + dz[:, 1], p.theta + dz[:, 2])
    assert _worst_overlap(q) < 0


def test_polish_returns_initial_packing_if_out_of_time():
    p = dilate(grid(9), 3.0, 3.02).canonical()
    q, side = slp_polish(p, seconds=0)
    np.testing.assert_allclose(q.x, p.x)
    np.testing.assert_allclose(q.y, p.y)
    assert side == p.side()
