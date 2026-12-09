"""Experiment: fault-line composition from every packing in the store (single block + grid refill).

    python scripts/run_faultline.py

For every stored packing (donor), find its fault-line blocks, compute the smallest side for each
reachable count, keep the best candidate per n, build it and offer it to the store (certified).
Then re-run the L-extension / deletion closure.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sqpack.compose import faultline as fl  # noqa: E402
from sqpack.construct.basic import delete_squares, grid, l_extension  # noqa: E402
from sqpack.experiments.registry import git_commit, log_run, new_exp_id  # noqa: E402
from sqpack.store.best_store import BestStore  # noqa: E402

MAX_N = 1000


def main() -> None:
    exp_id = new_exp_id()
    store = BestStore()
    before = store.total_score()
    t0 = time.time()
    best: dict[int, tuple[float, fl.Block]] = {}
    nblocks = 0
    for dn in sorted(store.index):
        donor = store.packing(dn)
        for b in fl.find_blocks(donor, dn):
            nblocks += 1
            for k, s in fl.best_sides(b, MAX_N).items():
                if s < store.side(k) - 1e-9 and s < best.get(k, (math.inf,))[0]:
                    best[k] = (s, b)
    print(f"{exp_id}: {nblocks} blocks from {len(store.index)} donors; {len(best)} candidate improvements "
          f"({time.time() - t0:.0f}s)", flush=True)

    improved = []
    for k in sorted(best):
        s, b = best[k]
        p = fl.build(b, store.packing(b.donor_n), s)
        if p.n > k:
            p = delete_squares(p, k)
        r = store.offer(p, exp_id=exp_id, source=p.meta.get("source", "faultline"))
        if r.accepted:
            improved.append(k)
    print(f"  offers: {len(improved)} accepted, total={store.total_score():.10f}", flush=True)

    # closure
    while True:
        changed = False
        for n in range(1, MAX_N + 1):
            base = store.packing(n) or grid(n)
            q = l_extension(base)
            if q.n <= MAX_N and store.offer(q, exp_id=exp_id, source=f"l_ext<-{n}").accepted:
                changed = True
                improved.append(q.n)
        for n in range(MAX_N - 1, 0, -1):
            if store.side(n + 1) < store.side(n) - 1e-12:
                donor = store.packing(n + 1)
                if donor is not None and store.offer(delete_squares(donor, n), exp_id=exp_id,
                                                     source=f"delete<-{n + 1}").accepted:
                    changed = True
                    improved.append(n)
        if not changed:
            break

    after = store.total_score()
    log_run({
        "exp_id": exp_id, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "algorithm": "fault-line composition: one donor block + upright grid refill, then closure",
        "n_range": f"1-{MAX_N}", "params": f"gap={fl.GAP}",
        "runtime_s": round(time.time() - t0, 1), "n_improved": len(set(improved)),
        "score_before": f"{before:.10f}", "score_after": f"{after:.10f}",
        "delta": f"{after - before:.10f}", "git_commit": git_commit(),
    })
    print(f"done: {before:.10f} -> {after:.10f}  ({len(set(improved))} improved, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
