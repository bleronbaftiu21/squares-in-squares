"""SLP polish: the LP step must respect its own linearised constraints, and a dilated packing must
recompress close to its start (regression for the unscaled HiGHS tolerance bug, 2026-12-07)."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from sqpack.construct.basic import grid
from sqpack.core import geometry
from sqpack.core.packing import Packing
from sqpack.polish._warm_lp import warm_solver
from sqpack.polish.slp import slp_polish, slp_step
from sqpack.search.lp_hopper import dilate
from sqpack.validate.certify import certify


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


def test_fast_polish_recompresses_and_certifies():
    p = dilate(grid(16), 4.0, 4.05)
    _, reference = slp_polish(p, iters=200, radius=1e-2)
    result, side = slp_polish(p, iters=200, radius=1e-2, fast=True)
    assert side <= reference + 1e-9
    assert certify(result).ok


def test_interior_point_polish_uses_the_same_acceptance_checks():
    p = dilate(grid(16), 4.0, 4.025)
    q, side = slp_polish(p, iters=100, radius=0.003, method="highs-ipm")
    assert side <= 4.0 + 1e-8
    assert _worst_overlap(q) <= -1e-15
    assert certify(q).ok


def test_screened_lp_preserves_full_step_objective():
    solver = warm_solver()
    if solver is None:
        pytest.skip("no HiGHS basis API installed")
    p = dilate(grid(16), 4.0, 4.045)
    angles = np.resize([0.0, 0.003, -0.004, 0.007], p.n)
    p = Packing(p.x, p.y, angles).canonical()
    radius = 1e-3
    kwargs = {"min_gap": 8.0 * radius**2}
    full = slp_step(p, p.side(), radius, **kwargs)
    screened = slp_step(p, p.side(), radius, _warm=solver, **kwargs)
    assert full is not None and screened is not None
    dz, dl = screened
    assert dl == pytest.approx(full[1], abs=1e-11, rel=0)
    assert _worst_overlap(Packing(p.x + dz[:, 0], p.y + dz[:, 1], p.theta + dz[:, 2])) < 0


def test_warm_lp_updates_coefficients_and_remaps_rows():
    solver = warm_solver()
    if solver is None:
        pytest.skip("no HiGHS basis API installed")
    cost = np.array([1.0, 0.0])
    first = csr_matrix([[-1.0, 0.0], [0.0, 1.0]])
    x, resolved = solver.solve_checked(cost, first, np.array([0.2, 0.5]), ["x floor", "y ceiling"], {})
    assert resolved
    assert x[0] == pytest.approx(-0.2)

    updated = csr_matrix([[0.0, 2.0], [-1.0, -1.0]])
    rhs = np.array([0.5, 0.4])
    x, resolved = solver.solve_checked(cost, updated, rhs, ["y ceiling", "x+y floor"], {})
    assert resolved
    np.testing.assert_allclose(x, [-0.65, 0.25], atol=1e-10, rtol=0)
    assert np.all(updated @ x <= rhs + 1e-10)

    x, resolved = solver.solve_checked(cost, updated, np.array([0.5, -2.0]), ["y ceiling", "x+y floor"], {})
    assert resolved and x is None
