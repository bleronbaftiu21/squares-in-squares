import numpy as np

from sqpack.construct.basic import grid
from sqpack.search import lp_hopper
from sqpack.search.local_repair import repair_disc
from sqpack.validate.certify import certify


def test_repair_disc_resolves_wall_and_frozen_neighbor():
    # The first square crosses the left wall and overlaps its frozen neighbor.
    seed = np.array([[0.494, 0.5, 0.03], [1.505, 0.5, 0.0], [0.5, 1.53, 0.0]])
    repaired = repair_disc(seed, 2.1, np.array([0.0, 1.01, 1.03]), 0.0, margins=(0.1,))
    assert repaired is not None
    result = np.column_stack((repaired.x, repaired.y, repaired.theta))
    np.testing.assert_array_equal(result[1:], seed[1:])
    assert repaired.corners().min() >= 0
    assert certify(repaired).ok


def test_repair_disc_rejects_an_overlap_between_frozen_squares():
    seed = np.array([[0.51, 0.51, 0.0], [2.5, 2.5, 0.0], [3.49, 2.5, 0.0]])
    assert repair_disc(seed, 5.0, np.array([0.0, 2.8, 3.6]), 0.0, margins=(1.0,)) is None


def test_repair_disc_handles_a_square_without_neighbors():
    seed = np.array([[0.49, 0.49, 0.0]])
    repaired = repair_disc(seed, 2.0, np.zeros(1), 0.0)
    assert repaired is not None
    assert repaired.corners().min() >= 0


def test_force_weight_cache_is_keyed_by_packing_coordinates(monkeypatch):
    calls = []

    def forces(packing):
        calls.append(packing.x.copy())
        return np.arange(1, packing.n + 1, dtype=float)

    lp_hopper._cached_force_weights.cache_clear()
    monkeypatch.setattr(lp_hopper, "contact_forces", forces)
    try:
        first = grid(9)
        second = grid(9)
        expected = np.arange(1, 10) / 45
        np.testing.assert_array_equal(lp_hopper._force_weights(first), expected)
        np.testing.assert_array_equal(lp_hopper._force_weights(second), expected)
        assert len(calls) == 1
        second.x[0] += 0.001
        np.testing.assert_array_equal(lp_hopper._force_weights(second), expected)
        assert len(calls) == 2
    finally:
        lp_hopper._cached_force_weights.cache_clear()


def test_force_trial_passes_the_local_repair_to_slp(monkeypatch):
    packing = grid(738)
    rng = np.random.default_rng(5)
    slack = 0.005

    def prepare(p, side, generator, slacks, sigmas, radii, *, local):
        assert p is packing and generator is rng and local
        assert (slacks, sigmas, radii) == ((slack,), (0.01,), (1.5, 3.0))
        return packing, slack

    def descend(repair, side, used_slack, iters, *, fast):
        assert repair is packing and used_slack == slack and iters == 80
        return repair, side

    monkeypatch.setattr(lp_hopper, "_prepare_force_trial", prepare)
    monkeypatch.setattr(lp_hopper, "_descend_force_trial", descend)
    repaired, side = lp_hopper.force_trial(packing, packing.side(), rng)
    assert repaired is packing and side == packing.side()
