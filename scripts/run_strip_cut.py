"""Strip removal by minimum vertex cut over the whole store: (n, L) -> (n - r, L - 1).

    python scripts/run_strip_cut.py [--n 10-1000]

For every stored packing, cut one row strip and one column strip (both orders) with the fewest
removed squares (``compose/strip_cut.py``), then offer the result to every m <= n - r it beats
(extra squares are dropped with ``delete_squares``). Only certified improvements enter the store.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sqpack.compose.strip_cut import strip_cut  # noqa: E402
from sqpack.construct.basic import delete_squares  # noqa: E402
from sqpack.experiments.registry import git_commit, log_run, new_exp_id  # noqa: E402
from sqpack.store.best_store import BestStore  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", default="10-1000")
    ap.add_argument("--h", type=float, default=1.0)
    args = ap.parse_args()
    lo, hi = (int(v) for v in args.n.split("-"))

    exp_id = new_exp_id()
    t0 = time.time()
    store = BestStore()
    before = store.total_score()
    improved: set[int] = set()
    for n in range(lo, hi + 1):
        donor = store.packing(n)
        if donor is None:
            continue
        for cols_first in (False, True):
            q = strip_cut(donor, args.h, cols_first=cols_first)
            if q is None:
                continue
            side = q.side()
            for m in range(q.n, 0, -1):
                if store.side(m) <= side + 1e-12:
                    break
                r = store.offer(delete_squares(q, m), exp_id=exp_id, source=f"strip_cut<-{n}")
                if r.accepted:
                    improved.add(m)
                    print(f"  n={m:4d}  {r.old_side:.12f} -> {r.new_side:.12f}  [strip_cut<-{n}]")
    after = store.total_score()
    print(f"done: {before:.10f} -> {after:.10f}  ({len(improved)} puzzles improved)")
    log_run({
        "exp_id": exp_id, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t0)),
        "algorithm": "strip removal by min vertex cut (row + column, both orders)",
        "n_range": args.n, "params": json.dumps({"h": args.h, "gap": 1e-12}),
        "runtime_s": round(time.time() - t0, 1), "n_improved": len(improved),
        "score_before": f"{before:.10f}", "score_after": f"{after:.10f}",
        "delta": f"{after - before:.10f}", "git_commit": git_commit(), "notes": "",
    })


if __name__ == "__main__":
    main()
