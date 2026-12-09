"""Merge packings from another store folder (e.g. a Kaggle notebook output) into ours.

    python scripts/merge_store.py path/to/other/best   [or a .zip of that folder]

Every packing is re-certified by our own store before it is accepted, so a merged result is
exactly as trustworthy as one produced locally. Only strictly better packings are accepted.
"""

from __future__ import annotations

import sys
import tempfile
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sqpack.experiments.registry import git_commit, log_run, new_exp_id  # noqa: E402
from sqpack.store.best_store import BestStore  # noqa: E402


def find_store_dir(root: Path) -> Path:
    if (root / "index.csv").exists():
        return root
    hits = sorted(root.rglob("index.csv"))
    if not hits:
        raise SystemExit(f"no index.csv found under {root}")
    return hits[0].parent


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    src = Path(sys.argv[1])
    tmp = None
    if src.suffix == ".zip":
        tmp = tempfile.TemporaryDirectory()
        with zipfile.ZipFile(src) as z:
            z.extractall(tmp.name)
        src = Path(tmp.name)
    other = BestStore(find_store_dir(src))
    ours = BestStore()
    exp_id = new_exp_id()
    before = ours.total_score()
    t0 = time.time()
    accepted = []
    for n in sorted(other.index):
        if other.side(n) >= ours.side(n) - 1e-13:
            continue
        p = other.packing(n)
        if p is None:
            continue
        source = f"merged:{other.index[n].get('source', '?')}:{other.index[n].get('exp_id', '')}"
        r = ours.offer(p, exp_id=exp_id, source=source)
        status = "accepted" if r.accepted else f"rejected ({r.reason})"
        print(f"  n={n:4d}  {r.old_side:.9f} -> {other.side(n):.9f}  {status}")
        if r.accepted:
            accepted.append(n)
    after = ours.total_score()
    log_run({
        "exp_id": exp_id, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "algorithm": f"merge store from {sys.argv[1]}", "n_range": "",
        "runtime_s": round(time.time() - t0, 1), "n_improved": len(accepted),
        "score_before": f"{before:.10f}", "score_after": f"{after:.10f}",
        "delta": f"{after - before:.10f}", "git_commit": git_commit(),
    })
    print(f"done: {before:.10f} -> {after:.10f}  ({len(accepted)} accepted)")
    if tmp:
        tmp.cleanup()


if __name__ == "__main__":
    main()
