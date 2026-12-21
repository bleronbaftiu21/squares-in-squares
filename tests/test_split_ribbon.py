import numpy as np
import pytest

from sqpack.construct.split_ribbon import GAP, Ribbon, _join, build
from sqpack.core.packing import Packing
from sqpack.validate.certify import certify


@pytest.mark.parametrize("horizontal", [(False, False), (False, True), (True, True)])
def test_split_ribbon_certifies_with_both_angles_and_uprights(horizontal):
    first = Ribbon(0.47, 3.6, 0.37, 0.51, 0.8, -0.18)
    second = Ribbon(0.67, 2.7, 0.12, 0.27, 1.2, 0.23)
    side = 9.81
    p = build(side, 4.7, 5.1, first, second, horizontal, (0.0, 0.74))
    assert set(np.unique(p.theta)) == {0, first.angle, second.angle}
    assert p.n > p.meta["tilted"] > 0
    certificate = certify(p)
    assert certificate.ok
    assert certificate.side <= side


def test_split_ribbon_is_deterministic():
    first = Ribbon(0.48, 4, 0, 0)
    second = Ribbon(0.69, 3, 0.5, 0.5)
    assert build(10.9, 5, 6, first, second).to_strings() == build(10.9, 5, 6, first, second).to_strings()


def test_join_keeps_two_squares_instead_of_the_one_that_blocks_them():
    left = Packing([0.5, 1.5 + GAP], [0.5, 0.5], [0.0, 0.0])
    right = Packing([1.0, 1.0], [0.75, 1.75 + GAP], [0.0, 0.0])
    joined = _join(left, right, GAP)
    assert joined.n == 3
    assert certify(joined).ok
