"""Baseline experiment: seed constructions, then close the store under L-extension and deletion.

    python scripts/run_baseline.py

Rules applied until nothing changes:
  * L-extension:  best(n) with side s  ->  candidate for n + floor(s+1) + floor(s) with side s+1
  * deletion:     best(n+1) with side s  ->  candidate for n with side <= s
Only certified improvements enter the store.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sqpack.construct.basic import corner_diamond, delete_squares, grid, l_extension  # noqa: E402
from sqpack.experiments.registry import git_commit, log_run, new_exp_id  # noqa: E402
from sqpack.store.best_store import BestStore  # noqa: E402

MAX_N = 1000


def main() -> None:
    exp_id = new_exp_id()
    t0 = time.time()
    store = BestStore()
    before = store.total_score()
    improved: set[int] = set()

    def offer(p, tag):
        if p.n > MAX_N:
            return False
        r = store.offer(p, exp_id=exp_id, source=tag)
        if r.accepted:
            improved.add(p.n)
            print(f"  n={p.n:4d}  {r.old_side:.12f} -> {r.new_side:.12f}  [{tag}]")
        return r.accepted

    print(f"{exp_id}: seeding")
    offer(corner_diamond(), "corner_diamond")

    rounds = 0
    while True:
        rounds += 1
        changed = False
        for n in range(1, MAX_N + 1):  # L-extension, ascending
            base = store.packing(n) or grid(n)
            changed |= offer(l_extension(base), f"l_ext<-{n}")
        for n in range(MAX_N - 1, 0, -1):  # deletion closure, descending
            if store.side(n + 1) < store.side(n) - 1e-13:
                donor = store.packing(n + 1)
                if donor is not None:
                    changed |= offer(delete_squares(donor, n), f"delete<-{n + 1}")
        print(f"round {rounds}: total={store.total_score():.10f}  improved so far={len(improved)}")
        if not changed:
            break

    after = store.total_score()
    log_run({
        "exp_id": exp_id, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "algorithm": "baseline: corner_diamond + l_extension + deletion closure",
        "n_range": f"1-{MAX_N}", "params": json.dumps({"gap": 1e-12}),
        "runtime_s": round(time.time() - t0, 1), "n_improved": len(improved),
        "score_before": f"{before:.10f}", "score_after": f"{after:.10f}",
        "delta": f"{after - before:.10f}", "git_commit": git_commit(),
    })
    print(f"done: {before:.10f} -> {after:.10f}  ({len(improved)} puzzles improved)")


if __name__ == "__main__":
    main()
