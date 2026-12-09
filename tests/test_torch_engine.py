import math

import numpy as np
import torch

from sqpack.core import geometry
from sqpack.search.torch_engine import (
    PackingSearch,
    SearchConfig,
    _pair_index,
    pair_penetration,
    penalties,
    polish_to_packing,
)
from sqpack.validate.certify import certify


def test_closed_form_penetration_matches_sat():
    rng = np.random.default_rng(0)
    n = 30
    z = np.c_[rng.uniform(0, 4, n), rng.uniform(0, 4, n), rng.uniform(0, 6, n)]
    c = geometry.corners(z[:, 0], z[:, 1], z[:, 2])
    pairs = np.array(np.triu_indices(n, 1)).T
    ref = geometry.pair_min_overlap(c, z[:, 2], pairs)
    pi, pj = _pair_index(n, "cpu")
    zt = torch.tensor(z).unsqueeze(0)
    t = zt[..., 2]
    pen = pair_penetration(zt[..., 0], zt[..., 1], torch.cos(t), torch.sin(t), pi, pj)[0].numpy()
    # Sign (overlap or not) always agrees with the official SAT.
    assert np.array_equal(pen > 0, ref > 0)
    # Values agree exactly for separated and shallow pairs; deep overlaps only grow faster.
    shallow = ref < 0.3
    assert np.allclose(pen[shallow], ref[shallow], atol=1e-12)
    assert np.all(pen[~shallow] >= ref[~shallow] - 1e-12)


def test_feasible_grid_has_zero_loss():
    x = np.array([0.5, 1.5, 0.5, 1.5])
    y = np.array([0.5, 0.5, 1.5, 1.5])
    z = torch.tensor(np.c_[x, y, np.zeros(4)]).unsqueeze(0)
    pi, pj = _pair_index(4, "cpu")
    loss, max_v = penalties(z, 2.0, 0.0, pi, pj)
    assert float(loss[0]) == 0.0 and float(max_v[0]) == 0.0


def test_search_finds_n5_near_optimum():
    torch.manual_seed(0)
    eng = PackingSearch(5, dtype=torch.float64)
    cfg = SearchConfig(walkers=32, steps=400, shrink=0.05, min_shrink=1e-3, seed=1)
    side, z = eng.compress(3.3, cfg)
    assert z is not None and side < 2.75  # grid is 3, optimum 2.7071
    p = polish_to_packing(z, side)
    assert p is not None
    r = certify(p)
    assert r.ok and r.side < 2.76 and r.side >= 2 + 1 / math.sqrt(2) - 1e-9
