from decimal import Decimal

import numpy as np

from sqpack.compose.block_transfer import (
    apply_seam,
    apply_upright_seam_rows,
    decompose,
    frame,
    geometry_cost,
    lattice_seams,
    linear_repair,
    repair,
    stitched_strip,
    tighten_orientation,
    trim_conflicts,
    whole_seams,
)
from sqpack.core.packing import Packing
from sqpack.validate.certify import certify, certify_rows


def rectangle(columns, rows, angle=0):
    points = np.array([(x, y) for x in range(columns) for y in range(rows)], dtype=float)
    points = points @ frame(angle).T
    return Packing(points[:, 0], points[:, 1], np.full(len(points), angle))


def test_decompose_distinguishes_lattice_phase_and_loose_squares():
    a = rectangle(3, 2, -0.48)
    a.theta[::2] += np.pi / 2
    b = rectangle(2, 2, -0.48).translated(7.33, 0.62)
    loose = Packing([9], [5], [0.72])
    p = Packing.concat([a, b, loose])
    blocks, singles = decompose(p)
    assert [len(block.indices) for block in blocks] == [6, 4]
    assert singles.tolist() == [10]
    assert np.isclose(blocks[0].angle, -0.48)


def test_tilted_band_lengthens_and_shortens_in_its_own_frame():
    p = rectangle(5, 2, 0.42)
    blocks, _ = decompose(p)
    direction = frame(0.42)[:, 0]
    for sign in (-1, 1):
        seam = next(s for s in lattice_seams(blocks[0], sign)
                    if s.change == 2 * sign and s.direction @ direction > 0.999 and not s.edge)
        q = apply_seam(p, seam)
        assert q.n == 10 + 2 * sign
        assert geometry_cost(q)[1] < 1e-12
        fitted, loose = decompose(q)
        assert len(fitted) == 1
        assert not len(loose)
        assert np.ptp(fitted[0].cells[:, 0]) == 4 + sign


def test_whole_strip_translates_loose_squares_with_the_high_half():
    p = Packing.concat([rectangle(4, 3), Packing([4.4], [0.1], [0.12])])
    blocks, loose = decompose(p)
    assert loose.tolist() == [12]
    for sign in (-1, 1):
        seam = next(s for s in whole_seams(p, blocks, sign)
                    if s.change == 3 * sign and s.direction[0] > 0.99 and 12 in s.shifted)
        q = apply_seam(p, seam)
        assert q.n == p.n + 3 * sign
        assert q.x[q.theta == 0.12][0] == 4.4 + sign


def test_exchange_removes_obstruction_and_keeps_inserted_tilt():
    p = Packing([0.0, 1.0, 2.0, 2.1], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.08])
    q = trim_conflicts(p, extra=1, inserted=1)
    assert q.x.tolist() == [0.0, 1.0, 2.1]


def test_contact_repair_certifies_and_respects_dilation_limit():
    p = rectangle(3, 3, 0)
    p.x[-1] -= 0.028
    p.y[-1] -= 0.018
    q = repair(p, side=3.01)
    assert q is not None
    assert certify(q).ok
    assert q.side() < 3.011
    assert repair(p, side=2.8, steps=90, dilation=0.01) is None


def test_stitched_strip_realizes_counts_across_distinct_lattices():
    p = Packing.concat([rectangle(4, 3), rectangle(4, 2).translated(0, 4.2)])
    blocks, _ = decompose(p)
    for sign in (-1, 1):
        options = stitched_strip(p, blocks, axis=0, cut=0.5, sign=sign, counts={3, 5})
        assert set(options) == {3, 5}
        q = options[5]
        assert q.n == p.n + 5 * sign
        assert geometry_cost(q)[1] < 1e-12
        assert np.isclose(np.ptp(q.x), np.ptp(p.x) + sign)


def test_fixed_angle_repair_preserves_angles_and_certifies():
    p = rectangle(3, 3, 0.31)
    p.x[4] -= 0.045
    q = linear_repair(p)
    assert q is not None
    assert np.array_equal(q.theta, p.theta)
    assert certify(q).ok


def test_whole_packing_rotation_improves_a_skewed_grid():
    p = rectangle(3, 3, 0.02)
    q = tighten_orientation(p)
    assert q.side() < p.side() - 0.05
    assert geometry_cost(q)[1] < 1e-12


def test_upright_seam_keeps_decimal_coordinates_and_clearance():
    gap = Decimal("1e-14")
    rows = [(str(x * (1 + gap)), str(y * (1 + gap)), "0") for x in range(4) for y in range(3)]
    p = Packing.from_strings(rows)
    seam = next(s for s in whole_seams(p, [], 1, layer_count=3) if s.direction[0] == 1)
    transferred = apply_upright_seam_rows(rows, seam, gap)
    assert len(transferred) == 15
    assert transferred[0] == rows[0]
    assert Decimal(transferred[-1][0]) - Decimal(rows[seam.copied[-1]][0]) == 1 + gap
    assert certify_rows(15, transferred).ok


def test_certification_uses_worse_path_even_below_float_resolution(monkeypatch):
    sides = iter(("1.00000000000000001", "1.00000000000000002"))

    def evaluate(_n, _rows):
        return True, 0.0, next(sides), "feasible"

    monkeypatch.setattr("sqpack.validate.certify.om.evaluate_single_puzzle", evaluate)
    result = certify_rows(1, [("0", "0", "0")])
    assert result.side_text == "1.00000000000000002"
