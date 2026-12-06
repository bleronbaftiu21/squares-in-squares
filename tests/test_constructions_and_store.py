import math

import numpy as np
import pytest

from sqpack.construct.basic import corner_diamond, delete_squares, grid, l_extension
from sqpack.core.packing import Packing
from sqpack.store.best_store import BestStore
from sqpack.submit.build import build_submission
from sqpack.submit.verify_file import official_total, score_file
from sqpack.validate.certify import certify
from sqpack.validate.kaggle_path import pandas_path_rows

S5 = 2 + 1 / math.sqrt(2)


def test_grid_certifies_at_ceil_sqrt():
    for n in (1, 2, 3, 7, 12):
        r = certify(grid(n))
        assert r.ok and r.side == math.ceil(math.sqrt(n))


def test_n5_goebel_optimum():
    r = certify(corner_diamond())
    assert r.ok
    assert r.side == pytest.approx(S5, abs=1e-10)


def test_n10_via_l_extension():
    p = l_extension(corner_diamond())
    assert p.n == 10
    r = certify(p)
    assert r.ok and r.side == pytest.approx(S5 + 1, abs=1e-10)


def test_exact_rotated_contact_is_rejected():
    """Zero gap with an irrational angle cannot be certified — the reason we keep a clearance."""
    r = certify(corner_diamond(gap=0.0))
    assert not r.ok


def test_overlap_is_rejected():
    p = Packing([0.5, 1.4], [0.5, 0.5], [0.0, 0.0])
    assert not certify(p).ok


def test_deletion_never_increases_side():
    p = l_extension(corner_diamond())
    q = delete_squares(p, 8)
    assert q.n == 8 and q.side() <= p.side() + 1e-15


def test_pandas_path_keeps_shortest_repr_values():
    p = corner_diamond()
    rows = p.to_strings()
    back = pandas_path_rows(5, rows)
    vals = np.array([[float(r["x"]), float(r["y"])] for r in back])
    assert np.allclose(vals, np.c_[p.x, p.y], atol=1e-15)


def test_store_accepts_only_certified_improvements(tmp_path):
    store = BestStore(tmp_path / "best")
    assert store.offer(grid(5)).accepted is False  # not better than grid fallback
    assert store.offer(Packing([0.5, 1.4], [0.5, 0.5], [0.0, 0.0])).accepted is False
    r = store.offer(corner_diamond(gap=1e-12))
    assert r.accepted and store.side(5) == pytest.approx(S5, abs=1e-10)
    assert store.offer(corner_diamond(gap=1e-9)).accepted is False  # worse than stored
    reloaded = BestStore(tmp_path / "best")
    assert reloaded.side(5) == store.side(5) and reloaded.packing(5).n == 5


def test_full_file_score_matches_official_entry_point(tmp_path):
    store = BestStore(tmp_path / "best")
    store.offer(corner_diamond())
    store.offer(l_extension(corner_diamond()))
    path = build_submission(store, tmp_path / "sub.csv", n_max=30)
    fs = score_file(path, n_max=30)
    assert not fs.rejected
    assert fs.total == pytest.approx(store.total_score(n_max=30), abs=1e-12)
    assert official_total(path, n_max=30) == pytest.approx(fs.total, abs=1e-12)
