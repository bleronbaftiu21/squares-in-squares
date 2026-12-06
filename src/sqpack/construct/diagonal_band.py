"""Goebel-type 45-degree diagonal band constructions with greedy corner-lattice fill.

Geometry
--------
Use rotated coordinates u = (x - y)/sqrt(2), v = (x + y)/sqrt(2). A square tilted by 45 degrees
is axis-aligned in (u, v). The container [0, L]^2 becomes |u| <= h(v), h(v) = min(v, sqrt(2) L - v).

Layout (parameters t_lo, t_hi, m):
  * a staircase of axis-aligned unit squares in the bottom-left corner, all cells (i, j) with
    i + j <= t_lo  (t_lo = -1: no staircase);
  * a band of m layers of 45-degree squares across the anti-diagonal, directly above that staircase;
  * a staircase in the top-right corner with i + j <= t_hi, which fixes the side L;
  * then every remaining free cell of the four corner-aligned unit lattices is filled greedily.

L = (sqrt(2) * (v_top + gap) + t_hi * (1 + gap) + 2) / 2, with v_top the top of the band.
Example: t_lo = t_hi = 0, m = 1 gives L = 2 + 1/sqrt(2), the optimal packing of 5 squares.
"""

from __future__ import annotations

import math

import numpy as np

from sqpack.core import geometry
from sqpack.core.packing import Packing

SQRT2 = math.sqrt(2.0)
DEFAULT_GAP = 1e-12


def _uv_to_xy(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return (v + u) / SQRT2, (v - u) / SQRT2


def band_squares(side: float, v_start: float, m: int, gap: float, shift: float = 0.0,
                 trim: int | list[int] = 0) -> Packing:
    """m layers of 45-degree squares with v in [v_start, v_start + m(1+gap) - gap].

    Each layer is centred on u = 0 (optionally shifted by ``shift`` along u) and holds as many
    squares as fit inside the container with clearance ``gap``, minus ``trim`` squares (trimming
    the layer ends frees the two corners the band points at for axis-aligned squares).
    """
    step = 1.0 + gap
    root2_l = SQRT2 * side
    us, vs = [], []
    for k in range(m):
        v0 = v_start + k * step
        v1 = v0 + 1.0
        half = min(v0, root2_l - v0, v1, root2_l - v1) - gap
        if half <= 0.5:
            continue
        # Squares occupy [c - 0.5, c + 0.5] in u, spaced by step, inside [-half, half].
        lo, hi = -half + shift, half
        count = math.floor((hi - lo - 1.0) / step + 1e-12) + 1 if hi - lo >= 1.0 else 0
        count -= trim[k] if isinstance(trim, (list, tuple)) else trim
        if count <= 0:
            continue
        first = -((count - 1) * step) / 2.0 + shift / 2.0
        centres = first + step * np.arange(count)
        centres = centres[(centres - 0.5 >= -half) & (centres + 0.5 <= half)]
        us.append(centres)
        vs.append(np.full(centres.shape[0], v0 + 0.5))
    if not us:
        return Packing(np.empty(0), np.empty(0), np.empty(0))
    u = np.concatenate(us)
    v = np.concatenate(vs)
    x, y = _uv_to_xy(u, v)
    return Packing(x, y, np.full(u.shape[0], math.pi / 4.0))


def _corner_lattice(side: float, corner: str, gap: float) -> Packing:
    """All unit cells of the lattice aligned to one corner that fit inside [0, side]^2,
    ordered by distance from that corner."""
    step = 1.0 + gap
    k = math.floor((side - 1.0) / step + 1e-12) + 1
    i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
    i, j = i.ravel(), j.ravel()
    order = np.argsort(i + j, kind="stable")
    i, j = i[order], j[order]
    lo_x = i * step
    lo_y = j * step
    if corner in ("TR", "BR"):
        lo_x = side - 1.0 - lo_x
    if corner in ("TR", "TL"):
        lo_y = side - 1.0 - lo_y
    return Packing(lo_x + 0.5, lo_y + 0.5, np.zeros(lo_x.shape[0]))


def _region_mask(cand: Packing, side: float, corner: str) -> np.ndarray:
    """Restrict each corner lattice to its own side of the container.

    BL/TR lattices fill the two halves below/above the anti-diagonal (where the band runs);
    TL/BR lattices fill the left/right halves of the main diagonal (the band's two ends).
    A lattice that strays into the opposite half is misaligned with those walls and wastes space.
    """
    v = (cand.x + cand.y) / SQRT2
    u = (cand.x - cand.y) / SQRT2
    mid = side / SQRT2
    return {"BL": v < mid, "TR": v > mid, "TL": u < 0, "BR": u > 0}[corner]


def lattice_fill(base: Packing, side: float, gap: float, order=("BL", "TR", "TL", "BR")) -> Packing:
    """Add every lattice cell (from each corner lattice, in ``order``, restricted to that corner's
    region) that keeps clearance >= gap/2 from all squares already placed."""
    placed = base
    for corner in order:
        cand = _corner_lattice(side, corner, gap)
        cand = cand.subset(_region_mask(cand, side, corner))
        if cand.n == 0:
            continue
        allp = Packing.concat([placed, cand])
        c = allp.corners()
        pairs = geometry.candidate_pairs(c, pad=gap)
        ok = np.ones(cand.n, dtype=bool)
        if pairs.shape[0]:
            ov = geometry.pair_min_overlap(c, allp.theta, pairs)
            bad = ov > -gap / 2.0
            nb = placed.n
            for a, b in pairs[bad]:
                # a < b always; a candidate conflicts with an already placed square,
                # or with a candidate from the same lattice (impossible unless rounding).
                if b >= nb:
                    ok[b - nb] = False
                if a >= nb:
                    ok[a - nb] = False
        placed = Packing.concat([placed, cand.subset(ok)])
    return placed


def band_side(t_lo: int, t_hi: int, m: int, gap: float = DEFAULT_GAP) -> tuple[float, float]:
    """Side length and band start v for parameters (t_lo, t_hi, m)."""
    step = 1.0 + gap
    v_lo_top = (t_lo * step + 2.0) / SQRT2 if t_lo >= 0 else 0.0
    v_start = v_lo_top + gap
    v_top = v_start + m * step - gap
    hi_extent = t_hi * step + 2.0 if t_hi >= 0 else 0.0
    side = (SQRT2 * (v_top + gap) + hi_extent) / 2.0
    return side, v_start


def build(t_lo: int, t_hi: int, m: int, gap: float = DEFAULT_GAP, shift: float = 0.0,
          trim: int | list[int] = 0) -> Packing:
    """Build the band packing. ``trim`` is one value for all layers or a list with one per layer."""
    side, v_start = band_side(t_lo, t_hi, m, gap)
    band = band_squares(side, v_start, m, gap, shift, trim)
    full = lattice_fill(band, side, gap)
    tag = trim if not isinstance(trim, (list, tuple)) else "[" + ",".join(map(str, trim)) + "]"
    full.meta = {"source": f"diag_band(t_lo={t_lo},t_hi={t_hi},m={m},trim={tag})", "side": side}
    return full
