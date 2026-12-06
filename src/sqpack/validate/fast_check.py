"""Fast float feasibility check that mirrors the official metric's float stage.

Decision per pair (official ``sat_check_float`` with tolerance 1e-8), using the minimum
projection overlap m over the 4 SAT axes:
    m < -tol  -> separated
    m >  tol  -> overlapping   (the official metric rejects the puzzle)
    otherwise -> undecided     (the official metric re-checks with interval arithmetic)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sqpack.core import geometry
from sqpack.core.packing import Packing

OFFICIAL_TOL = 1e-8


@dataclass
class FastCheckResult:
    status: str  # "ok" | "overlap" | "undecided"
    n_pairs: int
    n_undecided: int
    max_overlap: float  # largest min-axis overlap among tested pairs (>0 means real overlap)
    worst_pair: tuple[int, int] | None


def fast_check(p: Packing, tol: float = OFFICIAL_TOL) -> FastCheckResult:
    c = p.corners()
    pairs = geometry.candidate_pairs(c)
    if pairs.shape[0] == 0:
        return FastCheckResult("ok", 0, 0, -np.inf, None)
    m = geometry.pair_min_overlap(c, p.theta, pairs)
    k = int(np.argmax(m))
    worst = (int(pairs[k, 0]), int(pairs[k, 1]))
    max_ov = float(m[k])
    n_und = int(np.count_nonzero((m >= -tol) & (m <= tol)))
    if max_ov > tol:
        status = "overlap"
    elif n_und:
        status = "undecided"
    else:
        status = "ok"
    return FastCheckResult(status, int(pairs.shape[0]), n_und, max_ov, worst)
