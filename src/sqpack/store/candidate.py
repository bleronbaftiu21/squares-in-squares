"""Save a certified research gain for review."""

from __future__ import annotations

import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

from sqpack.validate.certify import CertResult, certify_rows


def save_candidate(result: CertResult, store_side: float, root: str | Path = "data/candidates") -> bool:
    if not result.ok or result.side is None or store_side - result.side < 1e-9:
        return False
    path = Path(root) / f"n_{result.n:04d}.csv"
    if path.exists():
        with path.open(newline="") as source:
            rows = [(r["x"], r["y"], r["angle"]) for r in csv.DictReader(source)]
        previous = certify_rows(result.n, rows)
        if previous.ok and previous.side <= result.side:
            return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile("w", dir=path.parent, newline="", delete=False) as output:
            tmp = Path(output.name)
            writer = csv.writer(output, lineterminator="\n")
            writer.writerow(["square_id", "x", "y", "angle"])
            writer.writerows((i, *coords) for i, coords in enumerate(result.rows))
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return True
