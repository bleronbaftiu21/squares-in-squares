"""Float64 contact-penalty compression followed by exact SLP."""

from __future__ import annotations

import math
import time
from collections import deque

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from sqpack.core import geometry
from sqpack.core.packing import Packing
from sqpack.polish.slp import slp_polish

_TRAVEL = 0.04
_CLEARANCE = 2e-11
_COMPETITIVE_GAP = 1e-6
_EXACT_ITERS = 380


@njit(cache=True)
def _smooth_abs(value, width):
    """Huber smoothing around an absolute-value kink, exact outside it."""
    if abs(value) >= width:
        return abs(value), math.copysign(1.0, value)
    return 0.5 * (width + value * value / width), value / width


@njit(cache=True)
def _penetration(z, pairs, width):
    """SAT penetration and derivatives, using the best of the four axes."""
    c, s = np.cos(z[:, 2]), np.sin(z[:, 2])
    value = np.empty(len(pairs))
    derivative = np.empty((len(pairs), 4))
    for k in range(len(pairs)):
        i, j = pairs[k]
        dx, dy = z[j, 0] - z[i, 0], z[j, 1] - z[i, 1]
        best = -1.0
        for axis in range(4):
            square = i if axis < 2 else j
            a, b = (c[square], s[square]) if axis % 2 == 0 else (-s[square], c[square])
            projection = dx * a + dy * b
            if abs(projection) > best:
                best = abs(projection)
                sign = math.copysign(1.0, projection)
                gx, gy = sign * a, sign * b
                gt = sign * (dy * a - dx * b)
                ti = gt if square == i else 0.0
                tj = gt if square == j else 0.0
        cd, sd = c[i] * c[j] + s[i] * s[j], c[i] * s[j] - s[i] * c[j]
        ac, dc = _smooth_abs(cd, width)
        abs_sin, ds = _smooth_abs(sd, width)
        angular = 0.5 * (dc * sd - ds * cd)
        value[k] = 0.5 * (1.0 + ac + abs_sin) - best
        derivative[k, 0] = gx
        derivative[k, 1] = gy
        derivative[k, 2] = angular - ti
        derivative[k, 3] = -angular - tj
    return value, derivative


@njit(cache=True)
def _energy(z, pairs, side, width):
    pen, deriv = _penetration(z, pairs, width)
    grad = np.zeros_like(z)
    loss = 0.0
    for k in range(len(pairs)):
        residual = pen[k] + _CLEARANCE
        if residual <= 0.0:
            continue
        i, j = pairs[k]
        gx, gy, ti, tj = deriv[k]
        grad[i, 0] += gx * residual
        grad[j, 0] -= gx * residual
        grad[i, 1] += gy * residual
        grad[j, 1] -= gy * residual
        grad[i, 2] += ti * residual
        grad[j, 2] += tj * residual
        loss += residual * residual
    for i in range(len(z)):
        c, s = math.cos(z[i, 2]), math.sin(z[i, 2])
        ac, dc = _smooth_abs(c, width)
        abs_sin, ds = _smooth_abs(s, width)
        extent = 0.5 * (ac + abs_sin) + _CLEARANCE
        slope = 0.5 * (-dc * s + ds * c)
        for axis in range(2):
            coord = z[i, axis]
            lower = max(extent - coord, 0.0)
            upper = max(coord + extent - side, 0.0)
            loss += lower * lower + upper * upper
            grad[i, axis] += upper - lower
            grad[i, 2] += slope * (lower + upper)
    return 0.5 * loss, grad.ravel()


def _separate(z, pairs, meta):
    """Scale the centres just enough to clear the remaining SAT violations."""
    pen, _ = _penetration(z, pairs, 0.0)
    # Each best separating projection is at least 1 - penetration. The larger
    # centre distance also keeps every omitted pair separated.
    residual = max(0.0, float(pen.max(initial=0.0))) + _CLEARANCE
    if residual >= 0.5:
        return None
    xy = z[:, :2] / (1.0 - residual)
    q = Packing(*xy.T, z[:, 2], meta).canonical()
    corners = q.corners()
    near = geometry.candidate_pairs(corners)
    if geometry.pair_min_overlap(corners, q.theta, near).max(initial=-1.0) > -1e-15:
        return None
    return q


class _DescentForecast:
    """Extrapolate recent progress at comparable trust radii."""

    def __init__(self, store_side):
        self.target = store_side + _COMPETITIVE_GAP
        self.history = deque(maxlen=13)

    def update(self, side, radius, iteration):
        self.history.append((side, radius))
        if side <= self.target or len(self.history) < self.history.maxlen:
            return False
        sides, radii = np.asarray(self.history).T
        largest = radii.max()
        if largest > 1e-4 or largest > 4 * radii.min():
            return False
        decreases = -np.diff(sides[::4])
        if np.any(decreases <= 0):
            return False
        # Near a stall, project the quickest recent block over every remaining
        # iteration, including iterations that will reject a proposal. Allow
        # twice that rate plus a microunit of unmodeled improvement.
        remaining = _EXACT_ITERS - iteration
        linear_tail = 2 * (decreases.max() / 4) * remaining + _COMPETITIVE_GAP
        if largest <= 1e-5 and side - linear_tail > self.target:
            return True
        rate = max(decreases[1:] / decreases[:-1])
        if rate >= 0.8:
            return False
        # Allow much more remaining progress than the fitted geometric tail.
        optimistic_tail = 10 * decreases[-1] / (1 - rate) + 4 * largest
        return bool(side - optimistic_tail > self.target)


def structural_descent(p: Packing, incumbent_side: float, *, radius: float, store_side: float | None = None,
                       seconds: float | None = None, on_accept=None, early_stop: bool = True):
    """Return the best feasible packing, its side, and whether the forecast cut SLP short."""
    deadline = time.monotonic() + seconds if seconds is not None else math.inf
    coarse_end = time.monotonic() + min(15.0, seconds / 3 if seconds is not None else 15.0)
    q = p.canonical()
    side = q.side()
    for offset, smoothing in ((1e-3, 2e-7), (3e-5, 2e-8), (5e-7, 1e-10)):
        target = incumbent_side + offset
        if side <= target or time.monotonic() >= coarse_end:
            continue
        seed = np.column_stack((q.x, q.y, q.theta))
        # Undo the box dilation before optimization rather than letting the
        # wall penalty propagate the compression across a large packing.
        seed[:, :2] = target / 2 + (seed[:, :2] - side / 2) * ((target - 1) / (side - 1))
        reach = np.sqrt(2.0) * (1.0 + 2.0 * _TRAVEL) + 1e-9
        pairs = cKDTree(seed[:, :2]).query_pairs(reach, output_type="ndarray")
        flat = seed.ravel()

        def iterate(_):
            if time.monotonic() >= coarse_end:
                raise StopIteration

        def objective(z):
            return _energy(z.reshape(-1, 3), pairs, target, smoothing)

        result = minimize(objective, flat, jac=True, method="L-BFGS-B", callback=iterate,
                          bounds=list(zip(flat - _TRAVEL, flat + _TRAVEL)),
                          options={"maxiter": 900, "maxcor": 15, "ftol": 0.0, "gtol": 3e-12})
        candidate = _separate(result.x.reshape(-1, 3), pairs, q.meta)
        if candidate is not None and candidate.side() < side:
            q, side = candidate, candidate.side()
            if on_accept is not None:
                on_accept(side, 0.0, 0)

    forecast = _DescentForecast(incumbent_side if store_side is None else store_side)
    dropped = False

    def accepted(current, trust_radius, iteration):
        nonlocal dropped
        if on_accept is not None:
            on_accept(current, trust_radius, iteration)
        dropped = early_stop and forecast.update(current, trust_radius, iteration)
        return not dropped

    remaining = deadline - time.monotonic()
    if remaining > 0:
        # Starting with a trust radius comparable to the remaining gap avoids
        # repeatedly asking the LP to open clearance in an already tight box.
        finish_radius = min(radius, max(1e-5, 2 * max(0.0, side - incumbent_side)))
        method = "highs-ipm" if q.n >= 600 else "highs"
        q, side = slp_polish(q, iters=_EXACT_ITERS, radius=finish_radius, method=method,
                             seconds=None if seconds is None else remaining,
                             on_accept=accepted)
    return q, side, dropped
