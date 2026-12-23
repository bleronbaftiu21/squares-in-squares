"""Structural basin hops on unit-square packings."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from sqpack.core import geometry
from sqpack.core.packing import HALF_PI, Packing
from sqpack.polish.slp import slp_polish
from sqpack.polish.structural_descent import structural_descent
from sqpack.search.local_repair import repair_region
from sqpack.search.lp_hopper import _force_weights, dilate

ALL_MOVES = ("row_slide", "band_reangle", "block_rotate", "region_mirror", "hole_relocate")
# Keep the moves that produced certified new arrangements in the benchmark.
DEFAULT_MOVES = ("row_slide", "band_reangle", "block_rotate", "region_mirror")
CENTER_TOL = 1e-3


@dataclass
class Move:
    packing: Packing
    touched: np.ndarray


@dataclass
class Trial:
    status: str
    packing: Packing | None = None
    new_arrangement: bool = False


def _signed_angle(theta):
    return (theta + HALF_PI / 2) % HALF_PI - HALF_PI / 2


def _choose(indices, weights, rng):
    if weights is None:
        return int(rng.choice(indices))
    local = weights[indices]
    # Explore some zero-force sites too.
    probabilities = 0.8 * local / local.sum() + 0.2 / len(indices) if local.sum() else None
    return int(rng.choice(indices, p=probabilities))


def _rotation(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def _replace(p, idx, xy, theta) -> Move:
    z = np.column_stack((p.x, p.y, p.theta))
    z[idx, :2] = xy
    z[idx, 2] = theta
    return Move(Packing(*z.T, dict(p.meta)), idx)


def _rotate(p, xy, idx, delta) -> Move:
    center = xy[idx].mean(axis=0)
    return _replace(p, idx, center + (xy[idx] - center) @ _rotation(delta).T, p.theta[idx] + delta)


def _row_slide(p, xy, idx, weights, rng):
    for _ in range(min(len(idx), 8)):
        anchor = _choose(idx, weights, rng)
        idx = idx[idx != anchor]
        radius = rng.uniform(2.1, 5.1)
        # Follow either axis of the square's lattice, including tilted rows.
        for axis in rng.permutation(2):
            frame = _rotation(p.theta[anchor] + axis * HALF_PI)
            row = (xy - xy[anchor]) @ frame
            indices = np.flatnonzero((np.abs(row[:, 1]) <= 0.17) & (np.abs(row[:, 0]) <= radius))
            indices = indices[np.argsort(row[indices, 0])]
            segments = np.split(indices, np.flatnonzero(np.diff(row[indices, 0]) > 1.35) + 1)
            segment = next(segment for segment in segments if anchor in segment)
            if len(segment) >= 2:
                shift = rng.choice([-1, 1]) * rng.uniform(0.025, 0.20)
                return _replace(p, segment, xy[segment] + shift * frame[:, 0], p.theta[segment])
    return None


def _band_reangle(p, xy, idx, weights, rng):
    tilted = idx[np.abs(_signed_angle(p.theta)) >= np.deg2rad(12)]
    radius = rng.uniform(1.8, 3.6)
    tree = cKDTree(xy)
    for _ in range(min(len(tilted), 8)):
        anchor = _choose(tilted, weights, rng)
        close = np.asarray(tree.query_ball_point(xy[anchor], radius))
        neighbors = close[np.abs(_signed_angle(p.theta[close] - p.theta[anchor])) <= np.deg2rad(9)]
        # Grow the component so a second nearby band is not dragged with this one.
        frontier = [anchor]
        component = {anchor}
        while frontier:
            i = frontier.pop()
            adjacent = neighbors[np.linalg.norm(xy[neighbors] - xy[i], axis=1) <= 1.50]
            for j in adjacent:
                if j not in component:
                    component.add(j)
                    frontier.append(j)
        if len(component) >= 3:
            delta = rng.choice([-1, 1]) * np.deg2rad(rng.uniform(1.5, 5))
            return _rotate(p, xy, np.array(sorted(component)), delta)
        tilted = tilted[tilted != anchor]
    return None


def _block_rotate(p, xy, idx, weights, rng):
    angle = _signed_angle(p.theta)
    upright = idx[np.abs(angle) <= np.deg2rad(4)]
    tilted = idx[np.abs(angle) >= np.deg2rad(12)]
    source, target = (upright, tilted) if rng.integers(2) else (tilted, upright)
    if not len(target):
        return None
    lo = np.array(p.bounds()[:2])
    hi = lo + p.side()
    best, best_cost = None, np.inf
    seen = set()
    for _ in range(min(len(source), 16)):
        anchor = _choose(source, weights, rng)
        source = source[source != anchor]
        dist = np.linalg.norm(xy[target] - xy[anchor], axis=1)
        nearest = target[np.argmin(dist)]
        if dist.min() > 4:
            continue
        local = (xy - xy[anchor]) @ _rotation(angle[anchor])
        compatible = (np.abs(_signed_angle(angle - angle[anchor])) <= np.deg2rad(5))
        # Check both 2x2 blocks and dominoes near the interface. Rotating a block
        # in a tight lattice can penetrate several neighbours at once.
        for cells in (np.array([[0, 0], [1, 0], [0, 1], [1, 1]]),
                      np.array([[0, 0], [1, 0]]), np.array([[0, 0], [0, 1]])):
            for signs in rng.permutation([[1, 1], [-1, 1], [1, -1], [-1, -1]]):
                offsets = cells * signs
                distances = np.linalg.norm(local[:, None] - offsets, axis=2)
                distances[~compatible] = np.inf
                block = np.argmin(distances, axis=0)
                if np.all(distances[block, np.arange(len(block))] < 0.16):
                    delta = _signed_angle(angle[nearest] - angle[anchor])
                    key = tuple(sorted(block)), round(float(delta), 4)
                    if key in seen:
                        continue
                    seen.add(key)
                    edit = _rotate(p, xy, block, delta)
                    corners = edit.packing.corners()
                    pairs = geometry.candidate_pairs(corners)
                    pairs = pairs[np.isin(pairs, block).any(axis=1)]
                    pen = geometry.pair_min_overlap(corners, edit.packing.theta, pairs)
                    wall = np.maximum(lo - corners[block], corners[block] - hi)
                    cost = np.square(np.maximum(pen, 0)).sum() + np.square(np.maximum(wall, 0)).sum()
                    if cost < best_cost:
                        best, best_cost = edit, cost
    return best


def _region_mirror(p, xy, idx, weights, rng):
    anchor = _choose(idx, weights, rng)
    region = idx[np.linalg.norm(xy - xy[anchor], axis=1) <= rng.uniform(1.15, 2.45)]
    if len(region) < 2:
        return None
    center = xy[region].mean(axis=0)
    axis = int(rng.integers(4)) * HALF_PI / 2
    reflection = _rotation(2 * axis) @ np.diag([1.0, -1.0])
    return _replace(p, region, center + (xy[region] - center) @ reflection.T, 2 * axis - p.theta[region])


def _largest_hole(xy, theta, side):
    """Find a centre by sampling and refining the largest empty circle in the box."""
    tree = cKDTree(xy)
    c, s = np.cos(theta), np.sin(theta)

    def clearance(points):
        _, near = tree.query(points, k=np.arange(1, min(8, len(xy)) + 1))
        dx, dy = (points[:, None] - xy[near]).transpose(2, 0, 1)
        u = np.abs(dx * c[near] + dy * s[near]) - 0.5
        v = np.abs(-dx * s[near] + dy * c[near]) - 0.5
        distance = np.hypot(np.maximum(u, 0), np.maximum(v, 0)) + np.minimum(np.maximum(u, v), 0)
        wall = np.minimum(points, side - points).min(axis=1)
        return np.minimum(distance.min(axis=1), wall)

    axis = np.linspace(0, side, int(np.ceil(side / 0.18)) + 1)
    points = np.column_stack([a.ravel() for a in np.meshgrid(axis, axis)])
    best = points[np.argmax(clearance(points))]
    offsets = np.column_stack([a.ravel() for a in np.meshgrid(np.arange(-4, 5), np.arange(-4, 5))])
    for step in (0.045, 0.01125, 0.0028125):
        points = best + offsets * step
        best = points[np.argmax(clearance(points))]
    return best


def _hole_relocate(p, xy, idx, weights, rng):
    x0, y0, x1, y1 = p.bounds()
    origin = np.array([x0, y0])
    side = max(x1 - x0, y1 - y0)
    relative = xy - origin
    hole = _largest_hole(relative, p.theta, side)
    distances = np.linalg.norm(relative - hole, axis=1)
    crowd = np.asarray(cKDTree(xy).query_ball_point(xy, 1.55, return_length=True))
    eligible = idx[(distances >= 1.7) & (crowd >= np.median(crowd))]
    if not len(eligible):
        return None
    source = _choose(eligible, weights, rng)
    near = idx[distances <= np.sqrt(2)]
    angles = np.r_[0, p.theta[source], p.theta[near], np.pi / 4]
    pairs = np.column_stack((np.zeros(len(near), dtype=int), np.arange(1, len(near) + 1)))
    positions = np.vstack((hole, relative[near]))
    best = np.inf
    for theta in angles:
        orientation = np.r_[theta, p.theta[near]]
        corners = geometry.corners(*positions.T, orientation)
        overlap = geometry.pair_min_overlap(corners, orientation, pairs)
        wall = max(-corners[0].min(), corners[0].max() - side)
        cost = max(wall, overlap.max(initial=-np.inf))
        if cost < best:
            best, chosen = cost, theta
    return _replace(p, np.array([source]), (hole + origin)[None], chosen)


_PROPOSE = dict(zip(ALL_MOVES, (_row_slide, _band_reangle, _block_rotate, _region_mirror,
                               _hole_relocate), strict=True))


def propose_move(p: Packing, name: str, rng: np.random.Generator) -> Move | None:
    """Return the edited packing in the original frame and the moved square indices."""
    propose = _PROPOSE[name]
    if p.n < 2:
        return None
    return propose(p, np.column_stack((p.x, p.y)), np.arange(p.n), _force_weights(p), rng)


def same_centres(a: Packing, b: Packing, tol: float = CENTER_TOL) -> bool:
    """Compare unordered centres in the same frame to Euclidean tolerance."""
    if a.n != b.n:
        return False
    if not a.n:
        return True
    distances, nearest = cKDTree(np.column_stack((a.x, a.y))).query(np.column_stack((b.x, b.y)))
    # Feasible centres are at least one unit apart, so nearest matches are unambiguous at tol.
    return bool(np.all(distances <= tol) and np.unique(nearest).size == a.n)


def repair_move(p: Packing, move: Move, side: float, slack: float) -> tuple[Packing, Packing | None]:
    """Dilate around the original box and repair around the old and new centres of the edit."""
    larger = side + slack
    reference = dilate(p, side, larger)
    reference_xy = np.column_stack((reference.x, reference.y))
    old_xy = np.column_stack((p.x, p.y))
    move_xy = np.column_stack((move.packing.x, move.packing.y))
    target = reference_xy + (move_xy - old_xy) * ((larger - 1) / (side - 1))
    z = np.column_stack((target, move.packing.theta))
    touched = np.vstack((reference_xy[move.touched], target[move.touched]))
    distances, _ = cKDTree(touched).query(target)
    rep = repair_region(z, larger, distances, steps=350, travel=0.27)
    return reference, rep


def structural_trial(p: Packing, side: float, name: str, rng: np.random.Generator,
                     *, slack: float = 0.025, descent_seconds: float = 45.0,
                     two_stage: bool = False, store_side: float | None = None) -> Trial:
    """Propose, repair, skip near-identical seeds, and descend with exact SAT acceptance."""
    p = p.canonical()
    move = propose_move(p, name, rng)
    if move is None:
        return Trial("unavailable")
    reference, rep = repair_move(p, move, side, slack)
    if rep is None:
        return Trial("repair_failed")
    if same_centres(reference, rep):
        return Trial("same_repair")
    radius = min(0.003, slack / 4)
    if two_stage:
        q, _, dropped = structural_descent(rep, side, radius=radius, seconds=descent_seconds,
                                          store_side=store_side)
        if dropped:
            return Trial("dropped")
    else:
        q, _ = slp_polish(rep, iters=380, radius=radius, seconds=descent_seconds)
    return Trial("descended", q, not same_centres(p, q))
