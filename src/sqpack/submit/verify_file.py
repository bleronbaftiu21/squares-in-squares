"""Score a full submission file exactly as Kaggle does: pd.read_csv -> official score()."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from sqpack.validate import official_metric as om


@dataclass
class FileScore:
    total: float
    per_puzzle: list[tuple[int, float, str | None, str]]  # (n, score, L_text, reason)

    @property
    def rejected(self) -> list[tuple[int, str]]:
        return [(n, reason) for n, _, L, reason in self.per_puzzle if L is None]


def score_file(path: str | Path, n_max: int = 1000) -> FileScore:
    """Official score of a file; coordinates are passed to the metric as the exact strings."""
    submission = pd.read_csv(path, dtype={"x": str, "y": str, "angle": str})
    solution_ns = set(range(1, n_max + 1))
    sub = submission.drop(columns=["id"])
    puzzles = om._parse_submission_csv(sub.to_csv(index=False))
    total, results = om._evaluate_puzzles_parallel(puzzles, solution_ns)
    return FileScore(total, results)


def official_total(path: str | Path, n_max: int = 1000) -> float:
    """Same number as ``om.score``; kept separate so tests can compare the two."""
    solution = pd.DataFrame({"id": range(n_max), "n": range(1, n_max + 1)})
    return om.score(solution, pd.read_csv(path, dtype={"x": str, "y": str, "angle": str}), "id")


def grid_total(n_max: int = 1000) -> float:
    return sum(math.ceil(math.sqrt(n)) / math.sqrt(n) - 1.0 for n in range(1, n_max + 1))
