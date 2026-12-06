"""Packing data model: n unit squares given by centre (x, y) and rotation angle theta (radians)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from sqpack.core import geometry

HALF_PI = math.pi / 2.0


@dataclass
class Packing:
    """A candidate packing for puzzle ``n``.

    Coordinates are float64. A square is invariant under rotation by pi/2, so angles are
    kept in [0, pi/2) after ``canonical()``.
    """

    x: np.ndarray
    y: np.ndarray
    theta: np.ndarray
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=np.float64)
        self.y = np.asarray(self.y, dtype=np.float64)
        self.theta = np.asarray(self.theta, dtype=np.float64)
        if not (self.x.shape == self.y.shape == self.theta.shape) or self.x.ndim != 1:
            raise ValueError("x, y and theta must be 1-D arrays of equal length")

    # ------------------------------------------------------------------ basics
    @property
    def n(self) -> int:
        return int(self.x.shape[0])

    def corners(self) -> np.ndarray:
        """Corner coordinates, shape (n, 4, 2), same corner order as the official metric."""
        return geometry.corners(self.x, self.y, self.theta)

    def bounds(self) -> tuple[float, float, float, float]:
        c = self.corners()
        return float(c[..., 0].min()), float(c[..., 1].min()), float(c[..., 0].max()), float(c[..., 1].max())

    def side(self) -> float:
        """Bounding side length L = max(width, height) in float64 (fast estimate).

        The authoritative value is the official high-precision measurement in ``certify``.
        """
        x0, y0, x1, y1 = self.bounds()
        return max(x1 - x0, y1 - y0)

    def score(self) -> float:
        return self.side() / math.sqrt(self.n) - 1.0

    # ---------------------------------------------------------- transformations
    def canonical(self) -> Packing:
        """Translate so the bounding box starts at (0, 0) and reduce angles to [0, pi/2)."""
        x0, y0, _, _ = self.bounds()
        theta = np.mod(self.theta, HALF_PI)
        # Exact multiples of pi/2 become exactly 0 so axis-aligned squares stay exact.
        theta[np.isclose(theta, HALF_PI, rtol=0.0, atol=1e-15)] = 0.0
        return Packing(self.x - x0, self.y - y0, theta, dict(self.meta))

    def translated(self, dx: float, dy: float) -> Packing:
        return Packing(self.x + dx, self.y + dy, self.theta.copy(), dict(self.meta))

    def subset(self, keep: np.ndarray) -> Packing:
        """Packing made of the squares selected by the boolean/index array ``keep``."""
        return Packing(self.x[keep], self.y[keep], self.theta[keep], dict(self.meta))

    @staticmethod
    def concat(parts: list[Packing], meta: dict | None = None) -> Packing:
        return Packing(
            np.concatenate([p.x for p in parts]),
            np.concatenate([p.y for p in parts]),
            np.concatenate([p.theta for p in parts]),
            meta or {},
        )

    # ------------------------------------------------------------------- export
    def to_strings(self) -> list[tuple[str, str, str]]:
        """Shortest round-trip decimal strings (``repr``) for x, y, angle."""
        return [(repr(float(a)), repr(float(b)), repr(float(t))) for a, b, t in zip(self.x, self.y, self.theta)]

    @staticmethod
    def from_strings(rows: list[tuple[str, str, str]], meta: dict | None = None) -> Packing:
        arr = np.array([[float(a), float(b), float(t)] for a, b, t in rows], dtype=np.float64)
        return Packing(arr[:, 0], arr[:, 1], arr[:, 2], meta or {})
