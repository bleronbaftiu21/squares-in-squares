import numpy as np

from sqpack.compose.strip_cut import cut_rows, strip_cut
from sqpack.construct.basic import grid
from sqpack.core.packing import Packing
from sqpack.validate.certify import certify

STEP = 1.0 + 1e-9


def _offset_columns(k: int) -> Packing:
    """k columns of k squares, every column at its own height, so no straight row band exists."""
    xs, ys = [], []
    for c in range(k):
        off = 0.9 * c / k
        for r in range(k):
            xs.append(0.5 + c * STEP)
            ys.append(0.5 + off + r * STEP)
    return Packing(np.array(xs), np.array(ys), np.zeros(len(xs)))


def test_grid_loses_one_row_and_column():
    out = strip_cut(grid(36))
    assert out is not None
    assert out.n == 25
    assert abs(out.side() - 5.0) < 1e-9
    assert certify(out).ok


def test_jogged_cut_removes_one_square_per_column():
    k = 6
    p = _offset_columns(k)
    out = cut_rows(p, h=1.0)
    assert out is not None
    assert out.n == p.n - k  # one square per column, each at its own height
    _, y0, _, y1 = out.bounds()
    assert y1 - y0 <= p.side() - 1.0 + 1e-9
    assert certify(out).ok
