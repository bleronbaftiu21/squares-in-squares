"""Build submissions/submission.csv from the store and score it exactly as Kaggle does.

    python scripts/build_submission.py [--skip-score]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sqpack.store.best_store import BestStore  # noqa: E402
from sqpack.submit.build import build_submission  # noqa: E402
from sqpack.submit.verify_file import score_file  # noqa: E402


def main() -> None:
    store = BestStore()
    path = build_submission(store, "submissions/submission.csv")
    expected = store.total_score()
    print(f"wrote {path}  (store expects {expected:.10f})")
    if "--skip-score" in sys.argv:
        return
    t0 = time.time()
    fs = score_file(path)
    print(f"official local score: {fs.total:.10f}  ({time.time() - t0:.1f}s)")
    if fs.rejected:
        print(f"WARNING: {len(fs.rejected)} puzzles rejected:")
        for n, reason in fs.rejected[:20]:
            print(f"  n={n}: {reason}")
        sys.exit(1)
    if abs(fs.total - expected) > 1e-9:
        print("WARNING: official score differs from store expectation")
        sys.exit(1)
    print("OK: every puzzle accepted, score matches the store.")


if __name__ == "__main__":
    main()
