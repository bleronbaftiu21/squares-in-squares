"""Lattice seams in certified donor packings and translation-only contact repair."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal, localcontext

import numpy as np
from numba import njit
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from sqpack.core import geometry
from sqpack.core.packing import HALF_PI, Packing


def frame(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def signed_angle(angle: np.ndarray) -> np.ndarray:
    return (angle + HALF_PI / 2) % HALF_PI - HALF_PI / 2


@dataclass
class Block:
    indices: np.ndarray
    angle: float
    cells: np.ndarray


def decompose(p: Packing, angle_tol: float = 0.025, cell_tol: float = 0.075):
    """Find connected, approximately unit-spaced lattices. Return blocks and loose indices.

    Check the full component against one fitted frame so adjacent contacts cannot chain
    indefinitely around a bend. Failed fits are split into straight runs and singletons.
    """
    xy = np.column_stack((p.x, p.y))
    i, j = cKDTree(xy).query_pairs(1.0 + cell_tol, output_type="ndarray").T
    d = xy[j] - xy[i]
    delta = signed_angle(p.theta[j] - p.theta[i])
    t = p.theta[i] + delta / 2
    u = np.cos(t) * d[:, 0] + np.sin(t) * d[:, 1]
    v = -np.sin(t) * d[:, 0] + np.cos(t) * d[:, 1]
    good = ((np.abs(delta) <= angle_tol)
            & (np.abs(np.maximum(np.abs(u), np.abs(v)) - 1) <= cell_tol)
            & (np.minimum(np.abs(u), np.abs(v)) <= cell_tol))
    i, j = i[good], j[good]
    # Classify edges in an angle convention shared across the ±45 degree wrap.
    direction = np.arctan2(xy[j, 1] - xy[i, 1], xy[j, 0] - xy[i, 0])
    axis = np.cos(2 * (direction - signed_angle(t[good]))) >= 0

    def components(first, second):
        graph = coo_matrix((np.ones(len(first)), (first, second)), shape=(p.n, p.n)).tocsr()
        _, labels = connected_components(graph, directed=False)
        order = np.argsort(labels, kind="stable")
        return np.split(order, np.flatnonzero(np.diff(labels[order])) + 1)

    def fit(ids):
        angle = float(np.angle(np.exp(4j * p.theta[ids]).mean()) / 4)
        local = (xy[ids] - xy[ids[0]]) @ frame(angle)
        origin = np.angle(np.exp(2j * np.pi * local).mean(axis=0)) / (2 * np.pi)
        cells = np.rint(local - origin).astype(int)
        if (np.max(np.abs(signed_angle(p.theta[ids] - angle))) <= angle_tol
                and np.max(np.abs(local - origin - cells)) <= cell_tol
                and len(np.unique(cells, axis=0)) == len(ids)):
            return Block(ids, angle, cells)
        return None

    blocks = []
    available = np.ones(p.n, dtype=bool)
    for edges in (np.ones(len(i), dtype=bool), axis, ~axis):
        take = edges & available[i] & available[j]
        for ids in components(i[take], j[take]):
            if len(ids) < 2:
                continue
            block = fit(ids)
            if block is not None:
                blocks.append(block)
                available[ids] = False
    blocks.sort(key=lambda b: -len(b.indices))
    return blocks, np.flatnonzero(available)


@dataclass
class Seam:
    """Kept squares on the high side translate by one or more cells along the cut normal."""

    family: str
    direction: np.ndarray
    step: int
    shifted: np.ndarray
    copied: np.ndarray
    removed: np.ndarray
    angle: float
    edge: bool = False

    @property
    def change(self) -> int:
        return len(self.copied) - len(self.removed)


def lattice_seams(block: Block, sign: int, max_layers: int = 2) -> Iterator[Seam]:
    family = "upright_block" if abs(block.angle) < 0.035 else "tilted_block"
    empty = np.empty(0, dtype=int)
    for axis, direction in enumerate(frame(block.angle).T):
        for orientation in (1, -1):
            coord = orientation * block.cells[:, axis]
            lo, hi = int(coord.min()), int(coord.max())
            vector = orientation * direction
            for width in range(1, max_layers + 1):
                for cut in range(lo, hi + 2 - width):
                    near = (coord >= cut) & (coord < cut + width)
                    layer = block.indices[near]
                    if not len(layer):
                        continue
                    high = block.indices[coord >= cut + width]
                    if sign > 0:
                        yield Seam(family, vector, width, high, layer, empty, block.angle,
                                   not len(high))
                    elif len(layer) < len(coord):
                        yield Seam(family, vector, -width, high, empty, layer, block.angle,
                                   not len(high) or cut == lo)


def whole_seams(p: Packing, blocks: list[Block], sign: int, width: int = 1, *,
                layer_count: int | None = None, perpendicular_to: np.ndarray | None = None,
                tilted_only: bool = False) -> Iterator[Seam]:
    """Move every square beyond a straight seam, including loose squares and other blocks."""
    xy = np.column_stack((p.x, p.y))
    # Principal upright axes and up to three distinct fitted tilted frames.
    angles = [0.0]
    for block in blocks:
        if len(block.indices) >= 3 and min(abs(signed_angle(block.angle - np.array(angles)))) > 0.08:
            angles.append(block.angle)
        if len(angles) == 4:
            break
    empty = np.empty(0, dtype=int)
    for angle in angles:
        if tilted_only and abs(angle) < 0.035:
            continue
        for direction in frame(angle).T:
            if perpendicular_to is not None and abs(direction @ perpendicular_to) >= 0.5:
                continue
            coord = xy @ direction
            # Thread the seam through cell boundaries in the fitted donor blocks.
            cuts = np.unique(np.round(coord - 0.5, 1))
            order = np.argsort(coord, kind="stable")
            sorted_coord = coord[order]
            start = np.searchsorted(sorted_coord, cuts)
            stop = np.searchsorted(sorted_coord, cuts + width)
            valid = (start < stop) & (stop < p.n) & (cuts >= sorted_coord[0] + 0.25)
            if layer_count is not None:
                valid &= stop - start == layer_count
            # Multiple cuts in a gap describe the same move.
            spans = np.unique(np.column_stack((start[valid], stop[valid])), axis=0)
            for left, right in spans:
                layer = order[left:right]
                high = order[right:]
                if sign > 0:
                    yield Seam("whole_strip", direction, width, high, layer, empty, angle)
                else:
                    yield Seam("whole_strip", direction, -width, high, empty, layer, angle)


def apply_seam(p: Packing, seam: Seam) -> Packing:
    xy = np.column_stack((p.x, p.y))
    keep = np.ones(p.n, dtype=bool)
    keep[seam.removed] = False
    offset = seam.step * seam.direction
    xy[seam.shifted] += offset
    xy = np.concatenate((xy[keep], xy[seam.copied] + offset))
    theta = np.concatenate((p.theta[keep], p.theta[seam.copied]))
    return Packing(xy[:, 0], xy[:, 1], theta)


def apply_upright_seam_rows(rows: list[tuple[str, str, str]], seam: Seam,
                            gap: Decimal) -> list[tuple[str, str, str]]:
    """Apply a cardinal strip to certified coordinate strings without a float round trip."""
    axis = int(np.argmax(np.abs(seam.direction)))
    if abs(seam.direction[axis]) != 1 or seam.direction[1 - axis] != 0:
        raise ValueError("the seam must have a cardinal direction")
    with localcontext(prec=110):
        offset = (1 + gap) * seam.step * int(seam.direction[axis])

        def shifted(row):
            out = list(row)
            out[axis] = str(Decimal(out[axis]) + offset)
            return tuple(out)

        moved = set(seam.shifted)
        removed = set(seam.removed)
        result = [shifted(row) if i in moved else row for i, row in enumerate(rows) if i not in removed]
        result.extend(shifted(rows[i]) for i in seam.copied)
    return result


def apply_disjoint_seams(p: Packing, seams: tuple[Seam, ...]) -> Packing:
    """Apply edits on disjoint blocks without changing their donor indices."""
    xy = np.column_stack((p.x, p.y))
    keep = np.ones(p.n, dtype=bool)
    copies = []
    for seam in seams:
        offset = seam.step * seam.direction
        xy[seam.shifted] += offset
        keep[seam.removed] = False
        copies.append((xy[seam.copied] + offset, p.theta[seam.copied]))
    coords = np.concatenate((xy[keep], *(x for x, _ in copies)))
    theta = np.concatenate((p.theta[keep], *(t for _, t in copies)))
    return Packing(coords[:, 0], coords[:, 1], theta)


def stitched_strip(p: Packing, blocks: list[Block], axis: int, cut: float,
                   sign: int, counts: set[int]) -> dict[int, Packing]:
    """Fit a board strip with independently oriented seams through its blocks.

    Dynamic programming chooses the closest piecewise-rigid approximation to the
    nominal cut for each requested unsigned count change.
    """
    xy = np.column_stack((p.x, p.y))
    normal = np.eye(2)[axis]
    maximum = max(counts)
    desired = np.where(xy[:, axis] >= cut + 1, sign, 0)
    ideal_layer = (xy[:, axis] >= cut) & (xy[:, axis] < cut + 1)
    covered = np.zeros(p.n, dtype=bool)
    groups = []
    for block in blocks:
        ids = block.indices
        covered[ids] = True
        values = xy[ids, axis]
        nominal = desired[ids]
        expected = ideal_layer[ids]
        shift = sign if np.count_nonzero(nominal) >= len(ids) / 2 else 0
        cost = float(np.sum((nominal - shift) ** 2) + 0.35 * expected.sum())
        best = {0: (cost, ids, shift * normal, None)}
        if values.max() >= cut - 1.0 and values.min() <= cut + 2.0:
            local = {index: i for i, index in enumerate(ids)}
            for seam in lattice_seams(block, sign, max_layers=1):
                amount = abs(seam.change)
                if amount > maximum or seam.direction @ normal < 0.60:
                    continue
                layer = seam.copied if sign > 0 else seam.removed
                if abs(xy[layer, axis].mean() - cut - 0.5) > 1.5:
                    continue
                affected = np.array([local[i] for i in seam.shifted], dtype=int)
                layer_local = np.array([local[i] for i in layer], dtype=int)
                discrepancy = -nominal[:, None] * normal
                discrepancy[affected] += seam.step * seam.direction
                offset = np.clip(-discrepancy.mean(axis=0), -0.5, 0.5)
                discrepancy += offset
                cost = float(np.sum(discrepancy ** 2)
                             + 0.40 * np.sum((xy[layer, axis] - cut - 0.5) ** 2)
                             + 0.35 * (expected.sum() + amount - 2 * expected[layer_local].sum()))
                if amount not in best or cost < best[amount][0]:
                    best[amount] = (cost, ids, offset, seam)
        groups.append(best)

    for i in np.flatnonzero(~covered):
        ids = np.array([i])
        choices = {0: (float(ideal_layer[i]) * 0.35, ids, desired[i] * normal, None)}
        if ideal_layer[i]:
            empty = np.empty(0, dtype=int)
            copied, removed = (ids, empty) if sign > 0 else (empty, ids)
            seam = Seam("loose", normal, sign, empty, copied, removed, 0.0)
            choices[1] = (0.8 if sign > 0 else 0.2, ids, np.zeros(2), seam)
        groups.append(choices)

    states = {0: (0.0, None)}
    for options in groups:
        updated = {}
        for subtotal, (old_cost, history) in states.items():
            for amount, option in options.items():
                total = subtotal + amount
                cost = old_cost + option[0]
                if total <= maximum and (total not in updated or cost < updated[total][0]):
                    updated[total] = (cost, (history, option))
        states = updated

    out = {}
    for amount in sorted(counts & states.keys()):
        positions = xy.copy()
        keep = np.ones(p.n, dtype=bool)
        copies = []
        _, history = states[amount]
        while history is not None:
            history, (_, ids, offset, seam) = history
            positions[ids] += offset
            if seam is not None:
                delta = seam.step * seam.direction
                positions[seam.shifted] += delta
                keep[seam.removed] = False
                if len(seam.copied):
                    copies.append((positions[seam.copied] + delta, p.theta[seam.copied]))
        coords = np.concatenate((positions[keep], *(x for x, _ in copies)))
        theta = np.concatenate((p.theta[keep], *(t for _, t in copies)))
        out[amount] = Packing(coords[:, 0], coords[:, 1], theta)
    return out


@njit(cache=True)
def _overlap_depth(x, y, c, s, pairs):
    depth = np.empty(len(pairs))
    for k, (i, j) in enumerate(pairs):
        dx, dy = x[j] - x[i], y[j] - y[i]
        cosine = c[i] * c[j] + s[i] * s[j]
        sine = s[i] * c[j] - c[i] * s[j]
        support = (1 + abs(cosine) + abs(sine)) / 2
        distance = max(abs(dx * c[i] + dy * s[i]), abs(-dx * s[i] + dy * c[i]),
                       abs(dx * c[j] + dy * s[j]), abs(-dx * s[j] + dy * c[j]))
        depth[k] = support - distance
    return depth


def _envelope(p: Packing):
    c, s = np.cos(p.theta), np.sin(p.theta)
    extent = 0.5 * (np.abs(c) + np.abs(s))
    pad = extent + geometry.AABB_PAD
    boxes = np.column_stack((p.x - pad, p.y - pad, p.x + pad, p.y + pad))
    pairs = geometry.aabb_candidate_pairs(boxes)
    return pairs, _overlap_depth(p.x, p.y, c, s, pairs), boxes


def geometry_cost(p: Packing) -> tuple[float, float, float]:
    """Return the bounding side, worst penetration and L2 overlap at the seams."""
    _, overlap, boxes = _envelope(p)
    positive = np.maximum(0, overlap)
    side = (boxes[:, 2:].max(axis=0) - boxes[:, :2].min(axis=0)).max() - 2 * geometry.AABB_PAD
    return float(side), float(positive.max(initial=0)), float(np.linalg.norm(positive))


def tighten_orientation(p: Packing, limit: float = 0.04) -> Packing:
    """Rotate a donor edit as a whole when the resized shape fits a tighter box."""
    corners = p.corners().reshape(-1, 2)
    xy = np.column_stack((p.x, p.y))
    center = 0.0
    radius = limit
    for _ in range(3):
        angles = np.linspace(max(-limit, center - radius), min(limit, center + radius), 9)
        angles = np.append(angles, center)
        lengths = [np.ptp(corners @ frame(angle).T, axis=0).max() for angle in angles]
        center = float(angles[np.argmin(lengths)])
        radius /= 4
    moved = xy @ frame(center).T
    return Packing(moved[:, 0], moved[:, 1], p.theta + center)


def trim_conflicts(p: Packing, extra: int, inserted: int) -> Packing:
    """Exchange inserted lattice cells for the original squares obstructing them."""
    if not 0 < extra < p.n - inserted:
        raise ValueError("the exchange must remove original squares")
    pairs, overlap, _ = _envelope(p)
    keep = np.ones(p.n, dtype=bool)
    original = p.n - inserted
    weights = np.zeros(p.n)
    for _ in range(extra):
        live = keep[pairs].all(axis=1)
        severity = np.maximum(overlap[live], 0) ** 2
        weights.fill(0)
        np.add.at(weights, pairs[live, 0], severity)
        np.add.at(weights, pairs[live, 1], severity)
        # If all remaining squares are feasible, trim at the exposed edge.
        weights[:original] += 1e-12 * np.abs(p.x[:original] - np.mean(p.x))
        weights[~keep] = -np.inf
        keep[np.argmax(weights[:original])] = False
    return p.subset(keep)


@njit(cache=True)
def _project(xy, pairs, cosines, sines, extents, side, gap, steps):
    for _ in range(steps):
        worst = 0.0
        for i, j in pairs:
            dx, dy = xy[j, 0] - xy[i, 0], xy[j, 1] - xy[i, 1]
            c = cosines[i] * cosines[j] + sines[i] * sines[j]
            s = sines[i] * cosines[j] - cosines[i] * sines[j]
            support = 0.5 * (1 + abs(c) + abs(s))
            projections = (dx * cosines[i] + dy * sines[i], -dx * sines[i] + dy * cosines[i],
                           dx * cosines[j] + dy * sines[j], -dx * sines[j] + dy * cosines[j])
            k = 0
            for a in range(1, 4):
                if abs(projections[a]) > abs(projections[k]):
                    k = a
            amount = support + gap - abs(projections[k])
            worst = max(worst, amount)
            if amount <= 0:
                continue
            owner = i if k < 2 else j
            ux, uy = cosines[owner], sines[owner]
            if k % 2:
                ux, uy = -uy, ux
            step = math.copysign(0.55 * amount, projections[k])
            for dim, u in ((0, ux), (1, uy)):
                xy[i, dim] -= step * u
                xy[j, dim] += step * u
        if worst < gap / 4:
            break
        for i in range(len(xy)):
            for dim in range(2):
                xy[i, dim] = max(extents[i], min(side - extents[i], xy[i, dim]))


def repair(p: Packing, side: float, steps: int = 120, dilation: float = 0.10) -> Packing | None:
    """Project shallow contacts, then remove residual overlap by bounded center dilation."""
    x0, y0, x1, y1 = p.bounds()
    xy = np.column_stack((p.x - (x0 + x1 - side) / 2, p.y - (y0 + y1 - side) / 2))
    c, s = np.cos(p.theta), np.sin(p.theta)
    extents = 0.5 * (np.abs(c) + np.abs(s))
    xy = np.clip(xy, extents[:, None], side - extents[:, None])
    for sweep in range(3):
        q = Packing(xy[:, 0], xy[:, 1], p.theta)
        pairs = geometry.candidate_pairs(q.corners(), pad=0.15)
        if not len(pairs):
            return q
        _project(xy, pairs, c, s, extents, side, 2e-9, steps // 3)
        if sweep % 2 == 0:
            xy[:] = xy[::-1]
            c, s, extents = c[::-1].copy(), s[::-1].copy(), extents[::-1].copy()
            p = Packing(p.x[::-1], p.y[::-1], p.theta[::-1])
    # Find the exact uniform dilation required on each nearby pair's easiest SAT axis.
    q = Packing(xy[:, 0], xy[:, 1], p.theta)
    pairs = geometry.candidate_pairs(q.corners())
    if not len(pairs):
        return q
    i, j = pairs.T
    d = xy[j] - xy[i]
    c, s = np.cos(p.theta), np.sin(p.theta)
    u = np.column_stack((c, s))
    v = np.column_stack((-s, c))
    axes = np.stack((u[i], v[i], u[j], v[j]), axis=1)
    distance = np.abs(np.einsum("md,mkd->mk", d, axes)).max(axis=1)
    support = 0.5 * (1 + np.abs(np.cos(p.theta[i] - p.theta[j]))
                     + np.abs(np.sin(p.theta[i] - p.theta[j])))
    scale = float(np.max((support + 2e-10) / np.maximum(distance, 1e-20), initial=1))
    if (scale - 1) * side > dilation:
        return None
    xy = (xy - side / 2) * scale + side / 2
    return Packing(xy[:, 0], xy[:, 1], p.theta).canonical()


def linear_repair(p: Packing, radius: float = 0.15, seconds: float = 3) -> Packing | None:
    """Repair with fixed angles and preserve the chosen separating axis of each pair."""
    q = p.canonical()
    pairs = geometry.candidate_pairs(q.corners(), pad=radius + 1e-8)
    i, j = pairs.T
    c, s = np.cos(q.theta), np.sin(q.theta)
    u = np.column_stack((c, s))
    v = np.column_stack((-s, c))
    xy = np.column_stack((q.x, q.y))
    axes = np.stack((u[i], v[i], u[j], v[j]), axis=1)
    projections = np.einsum("md,mkd->mk", xy[j] - xy[i], axes)
    selected = np.abs(projections).argmax(axis=1)
    order = np.arange(len(pairs))
    projection = projections[order, selected]
    normal = axes[order, selected] * np.where(projection >= 0, 1, -1)[:, None]
    delta = q.theta[i] - q.theta[j]
    support = 0.5 * (1 + np.abs(np.cos(delta)) + np.abs(np.sin(delta)))
    n = q.n
    rhs = np.concatenate((-support - 2e-9,
                          np.tile(-0.5 * (np.abs(c) + np.abs(s)) - 2e-9, 2)))
    columns = np.concatenate((np.column_stack((i, i + n, j, j + n)).ravel(),
                              np.column_stack((np.arange(2 * n), np.full(2 * n, 2 * n))).ravel()))
    rows = np.repeat(np.arange(len(rhs)), np.repeat([4, 2], [len(pairs), 2 * n]))
    values = np.concatenate((np.column_stack((normal, -normal)).ravel(), np.tile([1, -1], 2 * n)))
    matrix = coo_matrix((values, (rows, columns)), shape=(len(rhs), 2 * n + 1)).tocsr()
    lower = rhs[-2 * n:]
    centers = np.concatenate((q.x, q.y))
    bounds = list(zip(np.maximum(centers - radius, -lower), centers + radius, strict=True))
    bounds.append((math.sqrt(n), q.side() + 2 * radius + 1e-8))
    if any(lo > hi for lo, hi in bounds):
        return None
    objective = np.zeros(2 * n + 1)
    objective[-1] = 1
    result = linprog(objective, A_ub=matrix, b_ub=rhs, bounds=bounds, method="highs",
                     options={"time_limit": seconds, "primal_feasibility_tolerance": 1e-10,
                              "dual_feasibility_tolerance": 1e-10})
    if not result.success:
        return None
    return Packing(result.x[:n], result.x[n:2 * n], q.theta).canonical()
