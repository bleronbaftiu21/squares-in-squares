"""Per-puzzle store of the best certified packings. Never accepts a worse or uncertified packing.

Layout on disk (git-tracked):
    data/store/best/n_0005.csv   square_id,x,y,angle  (exact strings that were certified)
    data/store/best/index.csv    n,side,score,source,exp_id,certified_at
Puzzles absent from the store fall back to the grid when building a submission.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from sqpack.core.packing import Packing
from sqpack.validate.certify import CertResult, certify, certify_rows

INDEX_FIELDS = ["n", "side", "score", "source", "exp_id", "certified_at"]
MIN_IMPROVEMENT = 1e-13  # ignore "improvements" that are pure float noise


@dataclass
class OfferResult:
    accepted: bool
    n: int
    reason: str
    old_side: float
    new_side: float | None


class BestStore:
    def __init__(self, root: str | Path = "data/store/best") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index: dict[int, dict] = {}
        self._load_index()

    # ------------------------------------------------------------------ index
    @property
    def _index_path(self) -> Path:
        return self.root / "index.csv"

    def _load_index(self) -> None:
        if not self._index_path.exists():
            return
        with open(self._index_path, newline="") as f:
            for row in csv.DictReader(f):
                self.index[int(row["n"])] = row

    def _save_index(self) -> None:
        tmp = self._index_path.with_suffix(".tmp")
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=INDEX_FIELDS, lineterminator="\n")
            w.writeheader()
            for n in sorted(self.index):
                w.writerow({k: self.index[n].get(k, "") for k in INDEX_FIELDS})
        tmp.replace(self._index_path)

    # ------------------------------------------------------------------ access
    @staticmethod
    def grid_side(n: int) -> float:
        return float(math.ceil(math.sqrt(n)))

    def side(self, n: int) -> float:
        """Best certified side for n (grid side if nothing better is stored)."""
        row = self.index.get(n)
        return float(row["side"]) if row else self.grid_side(n)

    def rows(self, n: int) -> list[tuple[str, str, str]] | None:
        path = self.root / f"n_{n:04d}.csv"
        if n not in self.index or not path.exists():
            return None
        with open(path, newline="") as f:
            return [(r["x"], r["y"], r["angle"]) for r in csv.DictReader(f)]

    def packing(self, n: int) -> Packing | None:
        r = self.rows(n)
        return Packing.from_strings(r, {"source": self.index[n]["source"]}) if r else None

    # ------------------------------------------------------------------ offer
    def offer(self, p: Packing, exp_id: str = "", source: str | None = None) -> OfferResult:
        n = p.n
        old = self.side(n)
        # Cheap float gate before expensive certification.
        if p.side() >= old - MIN_IMPROVEMENT:
            return OfferResult(False, n, "not better (float estimate)", old, None)
        cert: CertResult = certify(p)
        if not cert.ok:
            return OfferResult(False, n, f"not certified: {cert.reason}", old, None)
        if cert.side >= old - MIN_IMPROVEMENT:
            return OfferResult(False, n, "not better (certified side)", old, cert.side)
        self._write(n, cert, exp_id, source or p.meta.get("source", "?"))
        return OfferResult(True, n, "accepted", old, cert.side)

    def offer_rows(self, n: int, rows: list[tuple[str, str, str]], exp_id: str = "", source: str = "?",
                   min_improvement: float = MIN_IMPROVEMENT) -> OfferResult:
        """Offer exact decimal strings (e.g. from an external submission) without re-rounding them.

        ``min_improvement=0`` accepts any certified gain: the side is computed by the official
        metric from the exact strings, so even a 1e-14 gain is real (used to merge public files).
        """
        old = self.side(n)
        cert = certify_rows(n, rows)
        if not cert.ok:
            return OfferResult(False, n, f"not certified: {cert.reason}", old, None)
        if cert.side >= old - min_improvement:
            return OfferResult(False, n, "not better (certified side)", old, cert.side)
        self._write(n, cert, exp_id, source)
        return OfferResult(True, n, "accepted", old, cert.side)

    def _write(self, n: int, cert: CertResult, exp_id: str, source: str) -> None:
        path = self.root / f"n_{n:04d}.csv"
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["square_id", "x", "y", "angle"])
            for sid, (x, y, a) in enumerate(cert.rows):
                w.writerow([sid, x, y, a])
        tmp.replace(path)
        self.index[n] = {
            "n": n,
            "side": cert.side_text,
            "score": repr(cert.score),
            "source": source,
            "exp_id": exp_id,
            "certified_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        self._save_index()

    # ------------------------------------------------------------------ summary
    def total_score(self, n_max: int = 1000) -> float:
        """Expected official total: stored puzzles at their certified score, the rest at grid."""
        total = 0.0
        for n in range(1, n_max + 1):
            total += self.side(n) / math.sqrt(n) - 1.0
        return total
