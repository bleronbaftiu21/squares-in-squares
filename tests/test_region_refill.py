import numpy as np
import torch

from sqpack.construct.basic import grid
from sqpack.search.region_refill import novel, refill


def test_refill_keeps_outside_squares_and_reports_overlap_free_walkers():
    p = grid(16)
    side = p.side() + 0.3
    z, ok, free = refill(p, side, (2.0, 2.0), 1.0, 32, torch.Generator().manual_seed(0), steps=600)
    q = p.canonical()
    fixed = np.setdiff1d(np.arange(16), free)
    assert free.size == 4
    assert np.allclose(z[:, fixed, 0].numpy(), q.x[fixed], atol=1e-6)
    assert bool(ok.any())


def test_novel_ignores_relabelling_and_quarter_turns():
    orig = np.array([[0.5, 0.5, 0.0], [1.5, 0.5, 0.0], [5.0, 5.0, 0.0]])
    same = orig[[1, 0, 2]] + np.array([[0, 0, np.pi / 2], [0, 0, 0], [0, 0, 0]])
    moved = orig.copy()
    moved[0, 2] = 0.5
    z = torch.tensor(np.stack([same, moved, moved]), dtype=torch.float32)
    assert novel(z, torch.tensor([True, True, True]), np.array([0, 1]), orig) == [1]
