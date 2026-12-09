"""Import published best-known packings (literature certificates) into the store.

    python scripts/import_literature.py /path/to/square-packing --commit 5a299b4

Source format (Evan Daniel's certificate format, evand/square-packing, MIT):
    # comment lines
    n S
    x y t        (one line per square; rationals "p/q" or decimals; t = tan(theta / 2))

Exact contacts in the rational witnesses cannot survive rounding to doubles, so each packing is
dilated about the box centre by a tiny factor (1 + delta) to open clearances, then certified by the
store with the official metric code. If that fails, a float64 polish with clearance is tried.
Team decision 2026-12-07: published literature packings may be used as starting points, with
citation; we only use repository states from before the competition start (2026-10-21).
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sqpack.core.packing import Packing  # noqa: E402
from sqpack.experiments.registry import git_commit, log_run, new_exp_id  # noqa: E402
from sqpack.search.torch_engine import polish_to_packing  # noqa: E402
from sqpack.store.best_store import BestStore  # noqa: E402

MAX_N = 1000
DELTAS = (1e-14, 1e-13, 1e-12, 1e-11)


def parse_certificate(path: Path) -> tuple[int, float, Packing] | None:
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    if not lines:
        return None
    head = lines[0].split()
    n, side = int(head[0]), float(Fraction(head[1]))
    rows = lines[1 : 1 + n]
    if len(rows) != n:
        return None
    xs, ys, ts = [], [], []
    for row in rows:
        a, b, t = row.split()[:3]
        xs.append(float(Fraction(a)))
        ys.append(float(Fraction(b)))
        ts.append(2.0 * math.atan(float(Fraction(t))))
    return n, side, Packing(np.array(xs), np.array(ys), np.array(ts))


def dilate(p: Packing, side: float, delta: float) -> Packing:
    c = side / 2.0
    lam = 1.0 + delta
    q = Packing(c + (p.x - c) * lam, c + (p.y - c) * lam, p.theta.copy())
    return q.canonical()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", help="path to a checkout of franciscouzo/square-packing")
    ap.add_argument("--commit", default="", help="commit id, recorded in the provenance")
    ap.add_argument("--polish", action="store_true", help="try a float64 polish when dilation fails")
    args = ap.parse_args()

    root = Path(args.repo) / "certificates"
    files: dict[int, list[Path]] = {}
    for f in sorted(root.rglob("*")):
        m = re.fullmatch(r"n(\d+)\.(cert|txt)", f.name)
        if m and int(m.group(1)) <= MAX_N:
            files.setdefault(int(m.group(1)), []).append(f)

    exp_id = new_exp_id()
    store = BestStore()
    before = store.total_score()
    t0 = time.time()
    accepted, failed = [], []
    for n in sorted(files):
        candidates = []
        for f in files[n]:
            parsed = parse_certificate(f)
            if parsed and parsed[0] == n:
                candidates.append((parsed[1], f, parsed[2]))
        for side, f, p in sorted(candidates, key=lambda c: c[0]):
            if side >= store.side(n) - 1e-12:
                break  # sorted by side: nothing better left for this n
            src = f"lit:franciscouzo/square-packing@{args.commit}:{f.relative_to(Path(args.repo))}"
            ok = False
            for delta in DELTAS:
                r = store.offer(dilate(p, side, delta), exp_id=exp_id, source=src)
                if r.accepted:
                    accepted.append(n)
                    ok = True
                    break
            if not ok and args.polish:
                q = polish_to_packing(np.stack([p.x, p.y, p.theta], 1), side)
                if q is not None and store.offer(q, exp_id=exp_id, source=src + " (polished)").accepted:
                    accepted.append(n)
                    ok = True
            if ok:
                break
            failed.append((n, str(f.name)))
        if n % 100 == 0:
            print(f"  up to n={n}: accepted {len(accepted)}, failed {len(failed)}", flush=True)

    after = store.total_score()
    log_run({
        "exp_id": exp_id, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "algorithm": "import literature certificates (franciscouzo/square-packing, pre-competition)",
        "n_range": f"1-{MAX_N}", "params": f"commit={args.commit} deltas={DELTAS} polish={args.polish}",
        "runtime_s": round(time.time() - t0, 1), "n_improved": len(set(accepted)),
        "score_before": f"{before:.10f}", "score_after": f"{after:.10f}",
        "delta": f"{after - before:.10f}", "git_commit": git_commit(),
        "notes": f"failed to certify: {failed[:30]}",
    })
    print(f"done: {before:.10f} -> {after:.10f}  accepted {len(set(accepted))}, failed {len(failed)}")


if __name__ == "__main__":
    main()
