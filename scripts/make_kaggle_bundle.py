"""Package the code and the current store for a private Kaggle dataset.

    python scripts/make_kaggle_bundle.py        -> dist/sqpack-kaggle.zip

Upload the zip as a PRIVATE Kaggle dataset (code may only be shared inside the team), then add
that dataset as input to notebooks/kaggle_gpu_search.ipynb.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = [
    "src", "scripts", "tests", "third_party", "docs/gap_targets.csv", "data/store/best",
    "experiments/log.csv",
    "pyproject.toml", "requirements.txt", "README.md",
]
SKIP_PARTS = {"__pycache__", ".pytest_cache"}


def main() -> None:
    out = ROOT / "dist" / "sqpack-kaggle.zip"
    out.parent.mkdir(exist_ok=True)
    count = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for item in INCLUDE:
            path = ROOT / item
            files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
            for f in files:
                if SKIP_PARTS & set(f.parts) or f.suffix in (".pyc", ".tmp"):
                    continue
                z.write(f, Path("sqpack") / f.relative_to(ROOT))
                count += 1
    print(f"wrote {out} ({count} files, {out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
