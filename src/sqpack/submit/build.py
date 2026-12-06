"""Build a full submission CSV (n = 1..1000) from the best store, grid as fallback."""

from __future__ import annotations

import csv
from pathlib import Path

from sqpack.construct.basic import grid
from sqpack.store.best_store import BestStore
from sqpack.validate.kaggle_path import HEADER

MAX_N = 1000


def build_submission(store: BestStore, out_path: str | Path, n_max: int = MAX_N) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    row_id = 0
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(HEADER)
        for n in range(1, n_max + 1):
            rows = store.rows(n) or grid(n).to_strings()
            if len(rows) != n:
                raise RuntimeError(f"store entry for n={n} has {len(rows)} rows")
            for sid, (x, y, a) in enumerate(rows):
                w.writerow([row_id, n, sid, x, y, a])
                row_id += 1
    return out_path
