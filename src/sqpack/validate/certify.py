"""Certification of a single puzzle with the official metric code, through both read paths."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from sqpack.core.packing import Packing
from sqpack.validate import kaggle_path
from sqpack.validate import official_metric as om
from sqpack.validate.fast_check import fast_check


@dataclass
class CertResult:
    ok: bool
    n: int
    side: float | None  # official high-precision L (max over both read paths), as float
    side_text: str | None  # official 50-decimal text of that L
    score: float  # official per-puzzle score (grid ceiling if rejected)
    reason: str
    rows: list[tuple[str, str, str]]  # the exact strings that were certified


def certify_rows(n: int, rows: list[tuple[str, str, str]]) -> CertResult:
    results = []
    for path_rows in (kaggle_path.raw_path_rows(n, rows), kaggle_path.pandas_path_rows(n, rows)):
        results.append(om.evaluate_single_puzzle(n, path_rows))
    bad = [r for r in results if r[2] is None]
    if bad:
        _, sc, _, reason = bad[0]
        return CertResult(False, n, None, None, sc, reason, rows)
    # Both paths feasible: take the worse (larger) measured side to be safe.
    worst = max(results, key=lambda r: Decimal(r[2]))
    return CertResult(True, n, float(worst[2]), worst[2], worst[1], "ok", rows)


def certify(p: Packing, precheck: bool = True) -> CertResult:
    """Certify a packing. A fast float pre-check rejects obvious overlaps without mpmath work."""
    rows = p.to_strings()
    if precheck:
        fc = fast_check(p)
        if fc.status == "overlap":
            return CertResult(False, p.n, None, None, om.infeasible_score(p.n),
                              f"fast_check overlap {fc.max_overlap:.3e} at {fc.worst_pair}", rows)
    return certify_rows(p.n, rows)
