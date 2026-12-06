"""First constructive families.

* ``grid(n)``           : trivial axis-aligned grid, L = ceil(sqrt(n)).
* ``corner_diamond()``  : n = 5, four corner squares + one square at 45 deg (Goebel), L = 2 + 1/sqrt(2).
* ``l_extension(p)``    : Friedman's rule s(n + floor(s+1) + floor(s)) <= s(n) + 1 — add an "L" of
                          axis-aligned squares along the top and right of an existing packing.

Every construction leaves a small clearance ``gap`` between neighbouring squares, because exact
contact between squares whose coordinates are irrational cannot be certified by the official
interval check (the puzzle would be rejected).
"""

from __future__ import annotations

import math

import numpy as np

from sqpack.core.packing import Packing

DEFAULT_GAP = 1e-12
SQRT2 = math.sqrt(2.0)


def grid(n: int) -> Packing:
    """Row-major grid in a ceil(sqrt(n)) x ceil(sqrt(n)) box. Exact decimal coordinates."""
    k = math.ceil(math.sqrt(n))
    idx = np.arange(n)
    x = (idx % k) + 0.5
    y = (idx // k) + 0.5
    return Packing(x, y, np.zeros(n), {"source": "grid"})


def corner_diamond(gap: float = DEFAULT_GAP) -> Packing:
    """n = 5: corner squares at the four corners, centre square rotated by 45 degrees.

    The rotated square is the diamond |dx| + |dy| <= sqrt(2)/2 around the centre. It must clear
    the inner corners (1, 1), etc., which requires L - 2 >= sqrt(2)/2.
    """
    side = 2.0 + SQRT2 / 2.0 + 3.0 * gap
    lo, hi = 0.5, side - 0.5
    x = np.array([lo, hi, lo, hi, side / 2.0])
    y = np.array([lo, lo, hi, hi, side / 2.0])
    theta = np.array([0.0, 0.0, 0.0, 0.0, math.pi / 4.0])
    return Packing(x, y, theta, {"source": "corner_diamond"})


def l_extension(p: Packing, gap: float = DEFAULT_GAP) -> Packing:
    """Add a top row and a right column of unit squares around packing ``p``.

    With s = side(p), the new side is s + 1 + 2*gap and the number of added squares is
    floor((s + 1 + 2*gap + gap) / (1 + gap)) along the top plus the right column below it.
    """
    q = p.canonical()
    x0, y0, x1, y1 = q.bounds()
    s = max(x1 - x0, y1 - y0)
    side = s + 1.0 + 2.0 * gap
    step = 1.0 + gap

    # Top row spans the full new width: y in [s + gap, s + 1 + gap].
    top_count = math.floor((side + gap) / step + 1e-12)
    while top_count > 0 and (top_count - 1) * step + 1.0 > side + 1e-15:
        top_count -= 1
    tx = 0.5 + step * np.arange(top_count)
    ty = np.full(top_count, s + gap + 0.5)

    # Right column below the top row: x in [s + gap, s + 1 + gap], y from 0 up to <= s.
    right_count = math.floor((s + gap) / step + 1e-12)
    while right_count > 0 and (right_count - 1) * step + 1.0 > s + 1e-15:
        right_count -= 1
    rx = np.full(right_count, s + gap + 0.5)
    ry = 0.5 + step * np.arange(right_count)

    out = Packing.concat(
        [q, Packing(tx, ty, np.zeros(top_count)), Packing(rx, ry, np.zeros(right_count))],
        {"source": f"l_extension({p.meta.get('source', '?')})"},
    )
    return out


def delete_squares(p: Packing, m: int) -> Packing:
    """Remove squares to go from p.n down to m squares; the side cannot increase.

    Removes squares with the largest max-corner coordinate first (a cheap heuristic that tends to
    free the top/right boundary).
    """
    if m >= p.n:
        return p
    c = p.corners()
    reach = np.maximum(c[..., 0].max(axis=1), c[..., 1].max(axis=1))
    keep = np.sort(np.argsort(reach, kind="stable")[: m])
    out = p.subset(keep)
    out.meta = {"source": f"delete({p.meta.get('source', '?')})"}
    return out
