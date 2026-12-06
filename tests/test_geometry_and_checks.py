import math

import numpy as np
import pytest

from sqpack.core import geometry
from sqpack.core.packing import Packing
from sqpack.validate import official_metric as om
from sqpack.validate.fast_check import fast_check


def test_corners_match_official():
    rng = np.random.default_rng(0)
    for _ in range(50):
        x, y, t = rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(0, 7)
        ours = geometry.corners(np.array([x]), np.array([y]), np.array([t]))[0]
        theirs = np.array(om.compute_corners_float(x, y, t))
        assert np.allclose(ours, theirs, atol=1e-15)


def test_side_of_rotated_square():
    p = Packing([0.0], [0.0], [math.pi / 4])
    assert p.side() == pytest.approx(math.sqrt(2))


@pytest.mark.parametrize(
    "x2,y2,t2,expected",
    [
        (1.5, 0.5, 0.0, "undecided"),       # exact edge contact -> needs interval check
        (1.6, 0.5, 0.0, "ok"),              # clear gap
        (1.4, 0.5, 0.0, "overlap"),         # overlap of 0.1
        (0.5, 1.5 + 1e-6, 0.3, "overlap"),  # rotated square pokes into the first one
    ],
)
def test_fast_check_decisions(x2, y2, t2, expected):
    p = Packing([0.5, x2], [0.5, y2], [0.0, t2])
    assert fast_check(p).status == expected


def test_fast_check_agrees_with_official_float_stage():
    rng = np.random.default_rng(1)
    for _ in range(300):
        x = rng.uniform(0, 1.6, 2)
        y = rng.uniform(0, 1.6, 2)
        t = rng.uniform(0, math.pi / 2, 2)
        p = Packing(x, y, t)
        sq = [om.Square(float(a), float(b), float(c)) for a, b, c in zip(x, y, t)]
        pairs = om.sort_and_sweep(sq)
        official = "ok"
        if pairs:
            official = {"separated": "ok", "overlapping": "overlap", "undecided": "undecided"}[
                om.sat_check_float(sq[0], sq[1])
            ]
        assert fast_check(p).status == official
