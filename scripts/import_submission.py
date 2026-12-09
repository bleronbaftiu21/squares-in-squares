"""Import packings from a public submission CSV (id,n,square_id,x,y,angle) into the store.

    python scripts/import_submission.py path/to/submission.csv --source "kaggle-public:owner/notebook"

Team decision 2026-12-07: public competition data (notebooks/datasets shared publicly with all
participants, allowed by the competition rules B.6) may be used. Every puzzle is offered to the store
only if it is strictly better, and it is certified with the official metric code first. The source
is recorded per puzzle in data/store/best/index.csv.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sqpack.core.packing import Packing  # noqa: E402
from sqpack.experiments.registry import git_commit, log_run, new_exp_id  # noqa: E402
from sqpack.store.best_store import BestStore  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--source", required=True)
    ap.add_argument("--any-gain", action="store_true",
                    help="accept every certified gain, even < 1e-12 (exact strings, official side)")
    args = ap.parse_args()

    puzzles: dict[int, dict[int, tuple[str, str, str]]] = defaultdict(dict)
    with open(args.csv, newline="") as f:
        reader = csv.DictReader(f)
        need = {"n", "square_id", "x", "y", "angle"}
        if not need.issubset(reader.fieldnames or []):
            print(f"skip {args.csv}: columns {reader.fieldnames} are not the submission format")
            return
        for r in reader:
            puzzles[int(r["n"])][int(r["square_id"])] = (r["x"].strip(), r["y"].strip(), r["angle"].strip())

    exp_id = new_exp_id()
    store = BestStore()
    before = store.total_score()
    t0 = time.time()
    accepted, failed = [], []
    for n in sorted(puzzles):
        rows_by_id = puzzles[n]
        if sorted(rows_by_id) != list(range(n)):
            failed.append((n, "bad square ids"))
            continue
        rows = [rows_by_id[i] for i in range(n)]
        p = Packing.from_strings(rows)
        if args.any_gain:
            if store.rows(n) == rows:  # identical strings: nothing to gain
                continue
            if p.side() > store.side(n) + 1e-12:  # clearly worse: skip the expensive certification
                continue
            if n not in store.index and p.side() >= store.side(n) - 1e-12:  # grid can't be beaten by ties
                continue
            r = store.offer_rows(n, rows, exp_id=exp_id, source=args.source + " (raw strings)",
                                 min_improvement=0.0)
            if r.accepted:
                accepted.append(n)
            elif "not certified" in r.reason:
                failed.append((n, r.reason[:60]))
            continue
        if p.side() >= store.side(n) - 1e-12:
            continue
        r = store.offer(p, exp_id=exp_id, source=args.source)  # shortest-repr doubles
        if not r.accepted and "not certified" in r.reason:
            r = store.offer_rows(n, rows, exp_id=exp_id, source=args.source + " (raw strings)")
        if r.accepted:
            accepted.append(n)
        elif "not certified" in r.reason:
            failed.append((n, r.reason[:60]))
        if n % 100 == 0:
            print(f"  up to n={n}: accepted {len(accepted)}, failed {len(failed)}", flush=True)

    after = store.total_score()
    log_run({
        "exp_id": exp_id, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "algorithm": f"import public submission ({args.source})", "n_range": "1-1000",
        "runtime_s": round(time.time() - t0, 1), "n_improved": len(accepted),
        "score_before": f"{before:.10f}", "score_after": f"{after:.10f}",
        "delta": f"{after - before:.10f}", "git_commit": git_commit(),
        "notes": f"failed: {failed[:20]}",
    })
    print(f"done: {before:.10f} -> {after:.10f}  accepted {len(accepted)}, failed {len(failed)}")


if __name__ == "__main__":
    main()
