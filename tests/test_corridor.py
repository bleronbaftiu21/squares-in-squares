import math

import numpy as np
import torch

from sqpack.construct.basic import corner_diamond, l_extension
from sqpack.search.corridor import insert_one, select_free
from sqpack.validate.certify import certify


def test_select_free_contains_tilted_squares():
    p = l_extension(corner_diamond())  # n = 10, one tilted square
    mask = select_free(p.canonical(), p.side())
    tilted = np.abs(np.mod(p.canonical().theta, math.pi / 2)) > 1e-9
    assert mask[tilted].all()


def test_insert_one_into_n10_beats_grid_for_n11():
    """Donor n = 10 (side 3.7071). Inserting one square must give a certified n = 11 below 4."""
    torch.manual_seed(0)
    donor = l_extension(corner_diamond())
    mask = np.ones(donor.n, dtype=bool)
    p = insert_one(donor, walkers=32, noise=0.25, seed=0, free_mask=mask, steps_per_mu=300)
    assert p is not None and p.n == 11
    r = certify(p)
    assert r.ok and r.side < 4.0
