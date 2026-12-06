import math

import pytest

from sqpack.construct import diagonal_band as db
from sqpack.validate.certify import certify
from sqpack.validate.fast_check import fast_check

R2 = 1 / math.sqrt(2)


@pytest.mark.parametrize(
    "params,n,side",
    [
        ((0, 0, 1, 1), 5, 2 + R2),   # optimal n = 5
        ((1, 1, 1, 0), 10, 3 + R2),  # optimal n = 10
        ((3, 3, 1, 0), 27, 5 + R2),  # Goebel: s(27) <= 5 + 1/sqrt(2)
        ((5, 5, 1, 1), 52, 7 + R2),  # literature: s(52) <= 7 + 1/sqrt(2)
        ((6, 8, 1, 0), 84, 9 + R2),  # literature: s(84) <= 9 + 1/sqrt(2)
    ],
)
def test_band_reproduces_literature(params, n, side):
    t_lo, t_hi, m, trim = params
    p = db.build(t_lo, t_hi, m, trim=trim)
    assert p.n >= n
    assert p.side() == pytest.approx(side, abs=1e-9)
    assert fast_check(p).status != "overlap"


def test_band_packing_certifies():
    p = db.build(3, 3, 1)
    r = certify(p)
    assert r.ok and r.side == pytest.approx(5 + R2, abs=1e-9)


def test_lattice_regions_do_not_steal_space():
    """Regression: the BL lattice must not fill the top-right half (n = 27 came out as 22)."""
    assert db.build(3, 3, 1).n == 27


def test_tilted_band_at_45_degrees_matches_diagonal_band():
    from sqpack.construct import tilted_band as tb

    band = tb.band(math.pi / 4, 5 + R2 + 1e-9, 1)
    ref = db.build(3, 3, 1)
    assert band.n == int((ref.theta > 0).sum()) == 7


def test_per_layer_trims_accept_a_list():
    uniform = db.build(8, 9, 2, trim=0)
    per_layer = db.build(8, 9, 2, trim=[0, 1])
    assert per_layer.n == uniform.n + 1  # 130 vs 129 squares at the same side
    assert per_layer.side() <= uniform.side() + 1e-12
    assert fast_check(per_layer).status != "overlap"
