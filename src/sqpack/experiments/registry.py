"""Experiment IDs and the shared experiment log (experiments/log.csv, git-tracked)."""

from __future__ import annotations

import csv
import subprocess
from datetime import UTC, datetime
from pathlib import Path

LOG_FIELDS = [
    "exp_id", "started_at", "algorithm", "n_range", "params", "runtime_s",
    "n_improved", "score_before", "score_after", "delta", "git_commit", "notes",
]


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001 - not a git checkout / no commits yet
        return "nogit"


def new_exp_id(log_path: str | Path = "experiments/log.csv", *, namespace: str = "EXP") -> str:
    today = datetime.now(UTC).strftime("%Y%m%d")
    prefix = f"{namespace}-{today}-"
    count = 0
    p = Path(log_path)
    if p.exists():
        with open(p, newline="") as f:
            count = sum(1 for r in csv.DictReader(f) if r["exp_id"].startswith(prefix))
    return f"{prefix}{count + 1:02d}"


def log_run(row: dict, log_path: str | Path = "experiments/log.csv") -> None:
    p = Path(log_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with open(p, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LOG_FIELDS})
