"""Emulation of how a submission reaches the official metric on Kaggle.

The metric's ``score()`` receives a pandas DataFrame and re-serialises it with ``to_csv``.
We certify two paths and require both:

* ``raw``    : our strings reach the metric unchanged (e.g. columns read as text);
* ``pandas`` : ``pd.read_csv(float_precision="round_trip")`` -> ``to_csv``, i.e. exact parsing of
               the decimal strings to doubles and back.

History: until 2026-12-07 the pandas path used ``read_csv`` defaults, whose fast float parser is not
round-trip exact. Evidence that Kaggle does not do that: a public notebook (prvsiyan/a-square-deal...)
scores 22.0815 on the leaderboard with 17-digit strings that pass the raw path but break under the
default parser (e.g. n = 109, 262, 365, 420). Our own files pass every variant.
"""

from __future__ import annotations

import csv
import io

import pandas as pd

from sqpack.validate import official_metric as om

HEADER = ["id", "n", "square_id", "x", "y", "angle"]


def rows_to_csv_text(n: int, rows: list[tuple[str, str, str]], start_id: int = 0) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(HEADER)
    for sid, (x, y, a) in enumerate(rows):
        w.writerow([start_id + sid, n, sid, x, y, a])
    return buf.getvalue()


def raw_path_rows(n: int, rows: list[tuple[str, str, str]]) -> list[dict]:
    """Rows as the metric sees them when strings are passed through unchanged."""
    return [{"n": str(n), "square_id": str(i), "x": x, "y": y, "angle": a} for i, (x, y, a) in enumerate(rows)]


def pandas_path_text(csv_text: str) -> str:
    """CSV text after exact ``pd.read_csv`` -> drop id -> ``to_csv`` (what ``score()`` does)."""
    df = pd.read_csv(io.StringIO(csv_text), float_precision="round_trip")
    df = df.drop(columns=["id"])
    return df.to_csv(index=False)


def pandas_path_rows(n: int, rows: list[tuple[str, str, str]]) -> list[dict]:
    text = pandas_path_text(rows_to_csv_text(n, rows))
    puzzles = om._parse_submission_csv(text)
    return puzzles.get(n, [])
