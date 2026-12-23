import numpy as np
import pytest

from sqpack.construct.basic import grid
from sqpack.core.packing import Packing
from sqpack.search import structural_moves as sm
from sqpack.validate.certify import certify


def _layout():
    xy = np.stack(np.meshgrid(np.arange(3) + 0.5, np.arange(3) + 0.5), axis=-1).reshape(-1, 2)
    patch = xy[:6] @ sm._rotation(np.pi / 6).T + [4.8, 0.0]
    return Packing(*np.vstack((xy, patch)).T, np.repeat([0.0, np.pi / 6], [9, 6])).canonical()


@pytest.mark.parametrize("name", sm.ALL_MOVES)
def test_proposals_change_only_reported_squares(name, monkeypatch):
    monkeypatch.setattr(sm, "_force_weights", lambda p: None)
    p = _layout()
    before = np.column_stack((p.x, p.y, p.theta))
    for seed in range(30):
        edit = sm.propose_move(p, name, np.random.default_rng(seed))
        if edit is not None:
            break
    assert edit is not None
    moved = edit.touched
    after = np.column_stack((edit.packing.x, edit.packing.y, edit.packing.theta))
    unchanged = np.setdiff1d(np.arange(p.n), moved)
    np.testing.assert_array_equal(before[unchanged], after[unchanged])
    np.testing.assert_array_equal(before, np.column_stack((p.x, p.y, p.theta)))
    assert edit.packing.n == p.n
    if name == "hole_relocate":
        assert len(moved) == 1
        assert np.linalg.norm(before[moved, :2] - after[moved, :2]) >= 1.7
    else:
        old, new = before[moved, :2], after[moved, :2]
        np.testing.assert_allclose(
            np.linalg.norm(old[:, None] - old, axis=2), np.linalg.norm(new[:, None] - new, axis=2)
        )


def test_largest_hole_finds_missing_grid_square():
    p = grid(9)
    keep = (p.x != 1.5) | (p.y != 1.5)
    xy = np.column_stack((p.x[keep], p.y[keep]))
    np.testing.assert_allclose(sm._largest_hole(xy, p.theta[keep], p.side()), [1.5, 1.5], atol=0.003)


def test_relocation_preserves_input_coordinate_frame(monkeypatch):
    monkeypatch.setattr(sm, "_force_weights", lambda p: None)
    p = grid(25)
    p = p.subset((p.x != 2.5) | (p.y != 2.5)).translated(8, -4)
    edit = sm.propose_move(p, "hole_relocate", np.random.default_rng(0))
    assert edit is not None
    np.testing.assert_allclose([edit.packing.x[edit.touched[0]], edit.packing.y[edit.touched[0]]],
                               [10.5, -1.5], atol=0.003)


def test_same_centres_is_unordered_and_has_a_tolerance():
    p = grid(9)
    reversed_p = p.subset(np.arange(p.n)[::-1]).translated(0.0009, 0)
    assert sm.same_centres(p, reversed_p)
    assert not sm.same_centres(p, reversed_p.translated(0.0002, 0))
    assert not sm.same_centres(p, reversed_p.subset(np.arange(p.n - 1)))


def test_repair_move_leaves_faraway_squares_dilated_only():
    p = grid(49)
    x = p.x.copy()
    x[0] -= 0.05
    edit = sm.Move(Packing(x, p.y, p.theta), np.array([0]))
    reference, repaired = sm.repair_move(p, edit, p.side(), 0.025)
    assert repaired is not None
    assert certify(repaired).ok
    assert repaired.x[0] >= 0.5
    far = np.hypot(reference.x - reference.x[0], reference.y - reference.y[0]) > 3.1
    for attr in ("x", "y", "theta"):
        np.testing.assert_array_equal(getattr(repaired, attr)[far], getattr(reference, attr)[far])


def test_trial_skips_repair_that_matches_the_dilated_incumbent(monkeypatch):
    p = grid(9)
    monkeypatch.setattr(sm, "propose_move", lambda q, name, rng: sm.Move(q, np.array([0])))
    monkeypatch.setattr(sm, "repair_move", lambda q, edit, side, slack: (q, q))

    def unexpected_descent(*args, **kwargs):
        pytest.fail("same centres should skip descent")

    monkeypatch.setattr(sm, "slp_polish", unexpected_descent)
    trial = sm.structural_trial(p, p.side(), "row_slide", np.random.default_rng(1))
    assert trial.status == "same_repair"


@pytest.mark.parametrize("returns_to_original", [False, True])
def test_trial_compares_descended_centres_to_original(monkeypatch, returns_to_original):
    p = grid(9)
    new = p.subset(np.arange(p.n - 1))
    new = Packing.concat([new, Packing([3.5], [0.5], [0])])
    edit = sm.Move(new, np.array([p.n - 1]))
    monkeypatch.setattr(sm, "propose_move", lambda q, name, rng: edit)
    monkeypatch.setattr(sm, "repair_move", lambda q, move, side, slack: (q, move.packing))
    descended = p if returns_to_original else new
    monkeypatch.setattr(sm, "slp_polish", lambda q, **kwargs: (descended, descended.side()))
    trial = sm.structural_trial(p, p.side(), "hole_relocate", np.random.default_rng(1))
    assert trial.status == "descended"
    assert trial.packing is descended
    assert trial.new_arrangement is not returns_to_original


def test_two_stage_trial_reports_forecast_cutoff(monkeypatch):
    p = grid(9)
    new = p.translated(0.01, 0)
    monkeypatch.setattr(sm, "propose_move", lambda *args: sm.Move(new, np.array([0])))
    monkeypatch.setattr(sm, "repair_move", lambda *args: (p, new))
    monkeypatch.setattr(sm, "structural_descent", lambda *args, **kwargs: (new, new.side(), True))
    trial = sm.structural_trial(p, p.side(), "row_slide", np.random.default_rng(1), two_stage=True)
    assert trial.status == "dropped"
    assert trial.packing is None
