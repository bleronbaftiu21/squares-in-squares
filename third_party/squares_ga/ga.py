"""Island genetic algorithm for packing n unit squares into the smallest square (Kaggle "Squares in Squares").

The design follows Jeroen Cottaar's 1st-place solution of Kaggle Santa 2025 ("genetic algorithm and GPU relaxation",
kaggle.com/competitions/santa-2025/writeups/1st-place-genetic-algorithm-and-gpu-relaxation, code github.com/jcottaar/packing),
adapted from trees to squares.

For one puzzle n:
  * ISLANDS islands of POP packings; every island works at its own box side L_i.
  * Each generation every island makes OFF children: a share --cross are crossovers (a block of squares copied from a mate),
    the rest get one random move (see mutate()).
  * All children of all islands are relaxed in one batched GPU launch: L-BFGS on the overlap energy
    (sum of squared penetration depths between squares, plus 4x the squared distance outside the box; 0 = no overlap).
  * Selection keeps the ELITE lowest energies and fills the rest with low-energy children that differ enough from those
    already kept (diversity filter).
  * An island whose best packing is (almost) overlap-free shrinks its box a little.  Islands that stop improving are
    restarted from a new start.
  * Every LEG_EVERY generations the island champions are relaxed in float64 on a ladder of slightly larger boxes; the
    smallest box without overlap becomes a candidate (runs/cand/*.npz) when it beats the current best packing.
"""
import argparse
import csv
import glob
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # notebook package: sq/ and sqga/ sit next to ga.py
from sq import bank  # noqa: E402
from sq.core import min_gap, normalize, side  # noqa: E402

ROOT = bank.ROOT
TAG = ("@" + os.environ["SQ_HOST_TAG"]) if os.environ.get("SQ_HOST_TAG") else ""


def strip_angle(m, W):
    """tilt t with (m+1) cos t + sin t = W (m+1 squares per row across width W; the strip law); None if none"""
    lo, hi = math.atan(1.0 / (m + 1)), math.pi / 4
    g = lambda t: (m + 1) * math.cos(t) + math.sin(t) - W
    if g(lo) < 0 or g(hi) > 0:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if g(mid) > 0: lo = mid
        else: hi = mid
    return (lo + hi) / 2


def tess_start(n, L, rng, kind, structured_only=False):
    """'block' = corner block of rows of m+1
    squares tilted by the strip-law angle for width m+f (30 % 45 deg), 'band' = full-width band of rows of K+1 tilted squares,
    'diag45' = 45-deg band along the diagonal; upright grid elsewhere; random squares fill up / random drops trim to n"""
    K = int(L); f = L - K; pts = []; t = math.pi / 4
    if kind == "diag45":
        s = math.sqrt(0.5); w = float(rng.integers(2, 6)); off = rng.uniform(0, 2 * s)
        for i in range(-2 * K - 4, 2 * K + 4):
            for j in range(-6, 7):
                x, y = off + (i - j) * s, off + (i + j) * s
                if s <= x <= L - s and s <= y <= L - s and abs(x - y) * s <= w / 2 - 0.5 + 1e-9:
                    pts.append((x, y, t))
        for i in range(K + 1):
            for j in range(K + 1):
                x, y = i + 0.5, j + 0.5
                if y <= L - 0.5 and x <= L - 0.5 and abs(x - y) * s >= w / 2 + s - 1e-9:
                    pts.append((x, y, 0.0))
    else:
        if kind == "band":
            m, W = K, L
        else:
            m = int(rng.integers(2, max(3, K - 1))); W = m + f
        t = strip_angle(m, W) if (kind == "band" or rng.random() < 0.7) else math.pi / 4
        if t is None:
            t = math.pi / 4
        c_, s_ = math.cos(t), math.sin(t); h = (c_ + s_) / 2
        per = int(math.floor((W - s_) / c_ + 1e-9))
        Hb = rng.uniform(0.25, 0.6) * L if kind == "band" else rng.uniform(0.4, 0.9) * L
        y0 = rng.uniform(0, L - Hb) if kind == "band" else 0.0
        r = 0
        while per > 0:
            yb = y0 + h + r / c_
            if yb + (per - 1) * s_ + h > y0 + Hb + 1e-9:
                break
            for k in range(per):
                pts.append((h + k * c_, yb + k * s_, t))
            r += 1
        ytop = (y0 + (r - 1) / c_ + (per - 1) * s_ + 2 * h) if r else y0
        if structured_only:
            return np.array(pts, float).reshape(-1, 3), t
        for i in range(K):
            for j in range(K + 1):
                x, y = L - 0.5 - i, L - 0.5 - j
                if y < 0.5 - 1e-9:
                    continue
                inside = (y + 0.5 > y0 and y - 0.5 < ytop) and (kind == "band" or x - 0.5 < W)
                if not inside:
                    pts.append((x, y, 0.0))
    if structured_only:
        return np.array(pts, float).reshape(-1, 3), t
    P = np.array(pts, float).reshape(-1, 3)
    if len(P) > n:
        P = P[np.sort(rng.choice(len(P), n, replace=False))]
    elif len(P) < n:
        r_ = n - len(P)
        P = np.vstack([P, np.column_stack([rng.uniform(0.5, L - 0.5, (r_, 2)), rng.uniform(0, math.pi / 2, r_)])])
    if rng.random() < 0.5:
        P[:, 0] = L - P[:, 0]; P[:, 2] = (-P[:, 2]) % (math.pi / 2)
    if rng.random() < 0.5:
        P[:, 1] = L - P[:, 1]; P[:, 2] = (-P[:, 2]) % (math.pi / 2)
    if rng.random() < 0.5:
        P[:, [0, 1]] = P[:, [1, 0]]; P[:, 2] = (-P[:, 2]) % (math.pi / 2)
    return P, kind + ("%.1f" % math.degrees(t) if kind != "diag45" else "")


def fit_box(P, L):
    """uniform contraction of the centres into [0, L] (all four walls)"""
    Q = normalize(P)
    S = side(Q)
    Q = Q.copy()
    Q[:, :2] = 0.5 + (Q[:, :2] - 0.5) * (L - 1.0) / max(S - 1.0, 1e-9)
    return Q


def descriptors(cp, X, L, g=8):
    """(B, 2 g^2) coarse occupancy: per-cell counts and mean |angle| (diversity measure)"""
    B, n, _ = X.shape
    ix = cp.clip((X[:, :, 0] / L * g).astype(cp.int32), 0, g - 1)
    iy = cp.clip((X[:, :, 1] / L * g).astype(cp.int32), 0, g - 1)
    cell = (cp.arange(B)[:, None] * (g * g) + ix * g + iy).ravel()
    cnt = cp.bincount(cell, minlength=B * g * g).reshape(B, g * g).astype(cp.float32)
    a = cp.abs(cp.mod(X[:, :, 2] + math.pi / 4, math.pi / 2) - math.pi / 4).ravel()
    ang = cp.bincount(cell, weights=a, minlength=B * g * g).reshape(B, g * g) / cp.maximum(cnt, 1)
    return cp.concatenate([cnt / max(n / (g * g), 1e-9), 4.0 * ang.astype(cp.float32)], 1)


def sym_seed(P, L, rng):
    """180 deg symmetric start (Cottaar: even-N islands constrained to 180 deg symmetry; a square is itself 180 deg
    symmetric, so odd n works too with a centre square).  Layout [genotype h | partners h | centre?]; the genotype is
    the half of P (fitted to L) on one side of a random line through the centre."""
    n = len(P)
    h = n // 2
    Q = fit_box(P, L)
    t = rng.uniform(0, math.pi)
    pr = (Q[:, 0] - L / 2) * math.cos(t) + (Q[:, 1] - L / 2) * math.sin(t)
    g = Q[np.argsort(pr)[:h]]
    X = np.vstack([g, np.column_stack([L - g[:, 0], L - g[:, 1], g[:, 2]])])
    if n % 2:
        X = np.vstack([X, [[L / 2, L / 2, float(rng.uniform(-0.8, 0.8))]]])
    return X


def mirror_seed(P, L, rng):
    """mirror-diagonal start: reflection across y = x maps (x, y, a) -> (y, x, -a); the r squares nearest the diagonal
    (|distance| < 0.35, parity n - r even) sit on it at 0 or 45 deg; genotype = the h squares on the upper side; a random x flip
    first, so anti-diagonal structures of the seed are tried too"""
    n = len(P); q = math.pi / 2
    Q = fit_box(P, L).copy()
    if rng.random() < 0.5:
        Q[:, 0] = L - Q[:, 0]; Q[:, 2] = (-Q[:, 2]) % q
    dist = (Q[:, 1] - Q[:, 0]) / math.sqrt(2)
    r = int((np.abs(dist) < 0.35).sum())
    if (n - r) % 2:
        r = r + 1 if r < n else r - 1
    o = np.argsort(np.abs(dist))
    D = Q[o[:r]].copy(); rest = Q[o[r:]]; dr = dist[o[r:]]
    D[:, 0] = D[:, 1] = 0.5 * (D[:, 0] + D[:, 1])
    am = D[:, 2] % q
    D[:, 2] = np.where((am > q / 4) & (am < 3 * q / 4), q / 2, 0.0)
    h = (n - r) // 2
    g = rest[np.argsort(-dr)[:h]]
    part = np.column_stack([g[:, 1], g[:, 0], (-g[:, 2]) % q])
    return np.vstack([g, part, D]), r


def mirror_symmetrize(cp, X, X0, L, r):
    """re-impose the mirror symmetry after a move (the pair member that moved more is the source)"""
    B, n, _ = X.shape; h = (n - r) // 2; q = math.pi / 2
    g, p = X[:, :h], X[:, h:2 * h]
    src_p = ((cp.abs(p - X0[:, h:2 * h]).sum(-1)) > (cp.abs(g - X0[:, :h]).sum(-1)))[:, :, None]
    mir_g = cp.stack([g[:, :, 1], g[:, :, 0], (-g[:, :, 2]) % q], -1)
    mir_p = cp.stack([p[:, :, 1], p[:, :, 0], (-p[:, :, 2]) % q], -1)
    Y = X.copy()
    Y[:, :h] = cp.where(src_p, mir_p, g)
    Y[:, h:2 * h] = cp.where(src_p, p, mir_g)
    return _mirror_diag(cp, Y, h, q)


def _mirror_diag(cp, Y, h, q):
    if Y.shape[1] > 2 * h:
        m = 0.5 * (Y[:, 2 * h:, 0] + Y[:, 2 * h:, 1])
        am = Y[:, 2 * h:, 2] % q
        Y[:, 2 * h:, 0] = m
        Y[:, 2 * h:, 1] = m
        Y[:, 2 * h:, 2] = cp.where((am > q / 4) & (am < 3 * q / 4), q / 2, 0.0)
    return Y


def mirror_average(cp, X, L, r):
    """mirror projection after a relaxation: pair means (angles: circular mean, period 90 deg)"""
    B, n, _ = X.shape; h = (n - r) // 2; q = math.pi / 2
    g, p = X[:, :h], X[:, h:2 * h]
    gx, gy = 0.5 * (g[:, :, 0] + p[:, :, 1]), 0.5 * (g[:, :, 1] + p[:, :, 0])
    a1, a2 = g[:, :, 2], (-p[:, :, 2]) % q
    ga = a1 + 0.5 * (((a2 - a1 + q / 2) % q) - q / 2)
    Y = X.copy()
    Y[:, :h, 0], Y[:, :h, 1], Y[:, :h, 2] = gx, gy, ga
    Y[:, h:2 * h, 0], Y[:, h:2 * h, 1], Y[:, h:2 * h, 2] = gy, gx, (-ga) % q
    return _mirror_diag(cp, Y, h, q)


def sym_any_avg(cp, X, L, s):
    return sym_average(cp, X, L) if int(s) == 1 else mirror_average(cp, X, L, int(s) - 2)


def sym_any_fix(cp, X, X0, L, s):
    return symmetrize(cp, X, X0, L) if int(s) == 1 else mirror_symmetrize(cp, X, X0, L, int(s) - 2)


def symmetrize(cp, X, X0, L):
    """re-impose the 180 deg symmetry after a move / relaxation: per pair, the member that moved more since X0 is the
    source (so moves applied to either half take effect); the centre square (odd n) is pinned to the centre."""
    B, n, _ = X.shape
    h = n // 2
    g, p = X[:, :h], X[:, h:2 * h]
    dg = cp.abs(g - X0[:, :h]).sum(-1)
    dp = cp.abs(p - X0[:, h:2 * h]).sum(-1)
    src_p = (dp > dg)[:, :, None]
    mir_g = cp.stack([L - g[:, :, 0], L - g[:, :, 1], g[:, :, 2]], -1)
    mir_p = cp.stack([L - p[:, :, 0], L - p[:, :, 1], p[:, :, 2]], -1)
    Y = X.copy()
    Y[:, :h] = cp.where(src_p, mir_p, g)
    Y[:, h:2 * h] = cp.where(src_p, p, mir_g)
    if n % 2:
        Y[:, 2 * h, 0] = L / 2
        Y[:, 2 * h, 1] = L / 2
    return Y


def sym_average(cp, X, L):
    """symmetric projection after a relaxation (removes float drift): pair means"""
    B, n, _ = X.shape
    h = n // 2
    g, p = X[:, :h], X[:, h:2 * h]
    gx = 0.5 * (g[:, :, 0] + L - p[:, :, 0])
    gy = 0.5 * (g[:, :, 1] + L - p[:, :, 1])
    Y = X.copy()
    Y[:, :h, 0], Y[:, :h, 1] = gx, gy
    Y[:, h:2 * h, 0], Y[:, h:2 * h, 1] = L - gx, L - gy
    Y[:, h:2 * h, 2] = Y[:, :h, 2]
    if n % 2:
        Y[:, 2 * h, 0] = L / 2
        Y[:, 2 * h, 1] = L / 2
    return Y


class GA:
    def __init__(self, a, cp, R32, R64, rng):
        self.a, self.cp, self.R32, self.R64, self.rng = a, cp, R32, R64, rng
        try:
            from gpu import Relaxer2W
            self.RW = Relaxer2W()
        except ImportError:          # older src without the GLS kernel
            self.RW = None
        self.live_fn = os.path.join(ROOT, "runs", "live", f"ga_live_c{a.part.split('/')[0]}.json")

    def live(self, rec):
        """live state for the dashboard (runs/live/ga_live_c<k>.json), written at most every 2 s"""
        now = time.time()
        if now - getattr(self, "_live_t", 0.0) < 2.0:
            return
        self._live_t = now
        rec["part"] = self.a.part
        try:
            with open(self.live_fn + ".tmp", "w") as fh:
                json.dump(rec, fh)
            os.replace(self.live_fn + ".tmp", self.live_fn)
        except OSError:
            pass

    # ---------------------------------------------------------------- offspring (Cottaar's move set, vectorized)
    def mutate(self, X, L):
        """X: (B, n, 3) cupy children (copies of parents) -> one move each, equal weights (pack_ga3.GASinglePopulation):
        move random square, jiggle square small (0.05, pi/6) / big (0.1, pi), jiggle cluster of 2-8 nearest squares small
        / big, translate-all by U(-L/2, L/2) with wrap-around, twist (angle U(-pi, pi) fading to 0 at radius U(0.5, 2))"""
        cp, rng = self.cp, self.rng
        B, n, _ = X.shape
        if B == 0:
            return X
        off_ = {int(x) for x in str(getattr(self.a, "moves_off", "") or "").split(",") if x.strip()}
        allowed_ = [k for k in list(range(10)) + [11, 12, 13, 14, 15, 16] if k not in off_]   # move kinds 0-9 and 11-16 (10 = crossover)
        mw_ = getattr(self, "_mw", None)
        if mw_ is None:                                          # weighted move choice (--move-weights kind:weight,...)
            mw_ = {}
            for tok in str(getattr(self.a, "move_weights", "") or "").split(","):
                if ":" in tok:
                    k_, v_ = tok.split(":"); mw_[int(k_)] = float(v_)
            self._mw = mw_
        if mw_:
            p_ = np.array([mw_.get(k, 0.0) for k in allowed_], float)
            p_ = p_ if p_.sum() > 0 else np.ones(len(allowed_))
            kind = np.asarray(allowed_)[rng.choice(len(allowed_), size=B, p=p_ / p_.sum())]
        else:
            kind = np.asarray(allowed_)[rng.integers(0, len(allowed_), size=B)]
        self.last_kinds = kind
        P_RES = float(getattr(self.a, "res_p", 0.0) or 0.0) if getattr(self, "_res_w", None) is not None else 0.0

        def pick_sq(bi):                                         # a random square; with probability P_RES one at or next to an overlap
            k_ = len(bi); out_ = cp.asarray(rng.integers(n, size=k_))
            if P_RES > 0:
                out_ = cp.where(cp.asarray(rng.random(k_) < P_RES), cp.random.choice(n, size=k_, p=self._res_w), out_)
            return out_

        def centre(bi, k_):                                      # centre of a move: anywhere, or near a square from pick_sq
            if P_RES > 0:
                return X[bi, pick_sq(bi), :2][:, None, :] + cp.asarray(rng.uniform(-0.5, 0.5, (k_, 1, 2)))
            return cp.asarray(rng.uniform(0, L, (k_, 1, 2)))
        idx = np.nonzero(kind == 0)[0]                           # move a random square anywhere
        if len(idx):
            bi, si = cp.asarray(idx), cp.asarray(rng.integers(n, size=len(idx)))
            X[bi, si, 0] = cp.asarray(rng.uniform(0.5, L - 0.5, len(idx)))
            X[bi, si, 1] = cp.asarray(rng.uniform(0.5, L - 0.5, len(idx)))
            X[bi, si, 2] = cp.asarray(rng.uniform(0, math.pi / 2, len(idx)))
        for kd, xy, th in ((1, 0.05, math.pi / 6), (2, 0.1, math.pi)):     # jiggle one square
            idx = np.nonzero(kind == kd)[0]
            if len(idx):
                bi = cp.asarray(idx); si = pick_sq(bi)
                X[bi, si, 0] = X[bi, si, 0] + cp.asarray(rng.uniform(-xy, xy, len(idx)))
                X[bi, si, 1] = X[bi, si, 1] + cp.asarray(rng.uniform(-xy, xy, len(idx)))
                X[bi, si, 2] = X[bi, si, 2] + cp.asarray(rng.uniform(-th, th, len(idx)))
        for kd, xy, th in ((3, 0.05, math.pi / 6), (4, 0.1, math.pi)):     # jiggle the 2-8 squares nearest a point
            idx = np.nonzero(kind == kd)[0]
            if len(idx):
                k = len(idx)
                bi = cp.asarray(idx)
                c = centre(bi, k)
                d2 = ((X[bi, :, :2] - c) ** 2).sum(-1)
                o = cp.argsort(d2, axis=1)[:, :8]
                m = cp.asarray(np.arange(8)[None, :] < rng.integers(2, 9, k)[:, None])
                bb = bi[:, None]
                for ax, amp in ((0, xy), (1, xy), (2, th)):
                    X[bb, o, ax] = X[bb, o, ax] + cp.asarray(rng.uniform(-amp, amp, (k, 8))) * m
        idx = np.nonzero(kind == 5)[0]                           # translate everything, wrap around the box
        if len(idx):
            bi = cp.asarray(idx)
            Y = X[bi]
            Y[:, :, :2] = cp.mod(Y[:, :, :2] + cp.asarray(rng.uniform(-L / 2, L / 2, (len(idx), 1, 2))), L)
            X[bi] = Y
        idx = np.nonzero(kind == 6)[0]                           # twist
        if len(idx):
            k = len(idx)
            bi = cp.asarray(idx)
            Y = X[bi]
            c = centre(bi, k)
            R = cp.asarray(rng.uniform(0.5, 2.0, (k, 1)))
            A = cp.asarray(rng.uniform(-math.pi, math.pi, (k, 1)))
            dx, dy = Y[:, :, 0] - c[:, :, 0], Y[:, :, 1] - c[:, :, 1]
            t = A * cp.clip(1.0 - cp.sqrt(dx * dx + dy * dy) / R, 0.0, 1.0)
            Y[:, :, 0] = c[:, :, 0] + cp.cos(t) * dx - cp.sin(t) * dy
            Y[:, :, 1] = c[:, :, 1] + cp.sin(t) * dx + cp.cos(t) * dy
            Y[:, :, 2] = Y[:, :, 2] + t
            X[bi] = Y
        q = math.pi / 2
        idx = np.nonzero(kind == 7)[0]                           # wind - compress toward a wall or corner
        if len(idx):
            k = len(idx); bi = cp.asarray(idx); Y = X[bi]
            dn = rng.integers(0, 8, k)
            mx = cp.asarray(np.array([1, 1, 0, 0, 1, 1, 1, 1], float)[dn])[:, None]
            my = cp.asarray(np.array([0, 0, 1, 1, 1, 1, 1, 1], float)[dn])[:, None]
            cx = cp.asarray(np.array([0, L, 0, 0, 0, L, 0, L], float)[dn])[:, None]
            cy = cp.asarray(np.array([0, 0, 0, L, 0, 0, L, L], float)[dn])[:, None]
            eps = cp.asarray(rng.uniform(0.002, 0.02, (k, 1)))
            Y[:, :, 0] = cx + (Y[:, :, 0] - cx) * (1.0 - eps * mx)
            Y[:, :, 1] = cy + (Y[:, :, 1] - cy) * (1.0 - eps * my)
            X[bi] = Y
        for kd in (8, 9):                                        # row slide / band re-angle
            idx = np.nonzero(kind == kd)[0]
            if not len(idx):
                continue
            k = len(idx); bi = cp.asarray(idx); Y = X[bi]; ar = cp.arange(k)
            am = cp.abs(((Y[:, :, 2] + q / 2) % q) - q / 2)       # distance of each angle from upright (mod 90)
            sc = cp.asarray(rng.random((k, n))) * ((am > 0.01) if kd == 9 else 1.0) + 1e-6 * cp.asarray(rng.random((k, n)))
            i0 = cp.argmax(sc, axis=1)                             # kd 9: a random tilted square
            a0, x0, y0 = Y[ar, i0, 2][:, None], Y[ar, i0, 0][:, None], Y[ar, i0, 1][:, None]
            same = cp.abs(((Y[:, :, 2] - a0 + q / 2) % q) - q / 2) < 0.01
            if kd == 8:
                ang = a0 + cp.asarray(rng.integers(0, 2, (k, 1)) * q)
                ux, uy = cp.cos(ang), cp.sin(ang)
                sel = same & (cp.abs(-(Y[:, :, 0] - x0) * uy + (Y[:, :, 1] - y0) * ux) < 0.3)
                dl = cp.asarray(rng.uniform(-0.3, 0.3, (k, 1))) * sel
                Y[:, :, 0] = Y[:, :, 0] + dl * ux
                Y[:, :, 1] = Y[:, :, 1] + dl * uy
            else:
                sel = same & (am[ar, i0][:, None] > 0.01)
                w = sel.astype(Y.dtype); cnt = cp.maximum(w.sum(1, keepdims=True), 1.0)
                mx_ = (Y[:, :, 0] * w).sum(1, keepdims=True) / cnt; my_ = (Y[:, :, 1] * w).sum(1, keepdims=True) / cnt
                th = cp.asarray(rng.uniform(-0.021, 0.021, (k, 1))) * w
                dx, dy = Y[:, :, 0] - mx_, Y[:, :, 1] - my_
                Y[:, :, 0] = mx_ + cp.cos(th) * dx - cp.sin(th) * dy
                Y[:, :, 1] = my_ + cp.sin(th) * dx + cp.cos(th) * dy
                Y[:, :, 2] = Y[:, :, 2] + th
            X[bi] = Y
        idx = np.nonzero(kind == 11)[0]                           # region mirror
        if len(idx):
            k = len(idx); bi = cp.asarray(idx); Y = X[bi]
            cx, cy = cp.asarray(rng.uniform(0, L, (k, 1))), cp.asarray(rng.uniform(0, L, (k, 1)))
            hw, hh = cp.asarray(rng.uniform(1.5, max(2.0, L / 4), (k, 1))), cp.asarray(rng.uniform(1.5, max(2.0, L / 4), (k, 1)))
            inr = (cp.abs(Y[:, :, 0] - cx) < hw) & (cp.abs(Y[:, :, 1] - cy) < hh)
            axm = cp.asarray(rng.integers(0, 2, (k, 1)).astype(bool))
            nx_ = cp.where(inr & axm, 2 * cx - Y[:, :, 0], Y[:, :, 0]); ny_ = cp.where(inr & ~axm, 2 * cy - Y[:, :, 1], Y[:, :, 1])
            Y[:, :, 0] = nx_; Y[:, :, 1] = ny_; Y[:, :, 2] = cp.where(inr, -Y[:, :, 2], Y[:, :, 2])
            X[bi] = Y
        idx = np.nonzero(kind == 16)[0]                           # arm_extend - an upright square joins a tilted row end
        if len(idx):
            k = len(idx); bi = cp.asarray(idx); Y = X[bi]; ar = cp.arange(k)
            tilt = cp.abs(((Y[:, :, 2] + q / 2) % q) - q / 2) > 0.01
            sc = cp.asarray(rng.random((k, n))) * tilt + 1e-6 * cp.asarray(rng.random((k, n)))
            i0 = cp.argmax(sc, axis=1); P0 = Y[ar, i0]
            dr = P0[:, 2] + cp.asarray(rng.integers(0, 4, k)) * q; ux, uy = cp.cos(dr)[:, None], cp.sin(dr)[:, None]
            same = cp.abs(((Y[:, :, 2] - P0[:, 2:3] + q / 2) % q) - q / 2) < 0.01
            rx, ry = Y[:, :, 0] - P0[:, 0:1], Y[:, :, 1] - P0[:, 1:2]
            along, perp = rx * ux + ry * uy, -rx * uy + ry * ux
            end_ = cp.max(cp.where(same & (cp.abs(perp) < 0.3), along, -1e9), axis=1)
            tx, ty = P0[:, 0] + (end_ + 1.0) * ux[:, 0], P0[:, 1] + (end_ + 1.0) * uy[:, 0]
            d2 = (Y[:, :, 0] - tx[:, None]) ** 2 + (Y[:, :, 1] - ty[:, None]) ** 2 + 1e6 * tilt
            j = cp.argmin(d2, axis=1); ok = (d2[ar, j] < 2.25) & tilt.any(1)
            Y[ar, j, 0] = cp.where(ok, tx, Y[ar, j, 0]); Y[ar, j, 1] = cp.where(ok, ty, Y[ar, j, 1])
            Y[ar, j, 2] = cp.where(ok, P0[:, 2], Y[ar, j, 2])
            X[bi] = Y
        idx = np.nonzero(kind == 15)[0]                           # block_rotate - rigid turn of a same-angle patch
        if len(idx):
            k = len(idx); bi = cp.asarray(idx); Y = X[bi]; ar = cp.arange(k)
            i0 = pick_sq(bi); P0 = Y[ar, i0]
            same = cp.abs(((Y[:, :, 2] - P0[:, 2:3] + q / 2) % q) - q / 2) < 0.01
            d2 = ((Y[:, :, :2] - P0[:, None, :2]) ** 2).sum(-1) + 1e6 * (~same)
            o = cp.argsort(d2, axis=1)[:, :40]
            m_ = cp.asarray(rng.integers(4, 41, k))[:, None]
            take = (cp.arange(40)[None, :] < m_) & (cp.take_along_axis(d2, o, axis=1) < 1e5)
            sel = cp.zeros(Y.shape[:2], bool); sel[ar[:, None], o] = take
            w = sel.astype(Y.dtype); cnt = cp.maximum(w.sum(1, keepdims=True), 1.0)
            mx_ = (Y[:, :, 0] * w).sum(1, keepdims=True) / cnt; my_ = (Y[:, :, 1] * w).sum(1, keepdims=True) / cnt
            big = rng.random(k) < 0.3
            mag = np.where(big, rng.uniform(5, 20, k), rng.uniform(0.5, 3, k)) * np.where(rng.random(k) < 0.5, -1, 1)
            th = cp.asarray(np.radians(mag))[:, None] * w
            dx, dy = Y[:, :, 0] - mx_, Y[:, :, 1] - my_
            Y[:, :, 0] = mx_ + cp.cos(th) * dx - cp.sin(th) * dy
            Y[:, :, 1] = my_ + cp.sin(th) * dx + cp.cos(th) * dy
            Y[:, :, 2] = Y[:, :, 2] + th
            X[bi] = Y
        idx = np.nonzero(kind == 14)[0]                           # join4 - 4 squares snapped into one 2x2 block
        if len(idx):
            k = len(idx); bi = cp.asarray(idx); Y = X[bi]; ar = cp.arange(k)
            i0 = pick_sq(bi); P0 = Y[ar, i0]
            rnd_ = cp.asarray(rng.random(k) < 0.2)
            d2 = ((Y[:, :, :2] - P0[:, None, :2]) ** 2).sum(-1)
            keys = cp.where(rnd_[:, None], cp.asarray(rng.random((k, n))), d2); keys[ar, i0] = -1.0
            sel = cp.argsort(keys, axis=1)[:, :4]
            th = P0[:, 2]; c_, s_ = cp.cos(th), cp.sin(th)
            Q = Y[ar[:, None], sel, :2]
            cen = cp.where(rnd_[:, None], P0[:, :2], Q.mean(1))
            rel = Q - cen[:, None, :]
            ang = (cp.arctan2(rel[:, :, 1], rel[:, :, 0]) - th[:, None] + math.pi) % (2 * math.pi) - math.pi
            order = cp.argsort(ang, axis=1)
            ox = cp.asarray([-0.5, 0.5, 0.5, -0.5]); oy = cp.asarray([-0.5, -0.5, 0.5, 0.5])
            for j in range(4):
                sj = sel[ar, order[:, j]]
                Y[ar, sj, 0] = cen[:, 0] + c_ * ox[j] - s_ * oy[j]
                Y[ar, sj, 1] = cen[:, 1] + s_ * ox[j] + c_ * oy[j]
                Y[ar, sj, 2] = th
            X[bi] = Y
        idx = np.nonzero(kind == 13)[0]                           # rotate45 - 1-9 nearest squares turn +-45 deg about their centroid
        if len(idx):
            k = len(idx); bi = cp.asarray(idx); Y = X[bi]
            c = centre(bi, k)
            o = cp.argsort(((Y[:, :, :2] - c) ** 2).sum(-1), axis=1)[:, :9]
            msk = cp.asarray(np.arange(9)[None, :] < rng.integers(1, 10, k)[:, None])
            ar = cp.arange(k)[:, None]
            sel = cp.zeros(Y.shape[:2], bool); sel[ar, o] = msk
            w_ = sel.astype(Y.dtype); cnt = cp.maximum(w_.sum(1, keepdims=True), 1.0)
            mx_ = (Y[:, :, 0] * w_).sum(1, keepdims=True) / cnt; my_ = (Y[:, :, 1] * w_).sum(1, keepdims=True) / cnt
            th = cp.asarray(np.where(rng.random((k, 1)) < 0.5, math.pi / 4, -math.pi / 4)) * w_
            dx, dy = Y[:, :, 0] - mx_, Y[:, :, 1] - my_
            Y[:, :, 0] = mx_ + cp.cos(th) * dx - cp.sin(th) * dy
            Y[:, :, 1] = my_ + cp.sin(th) * dx + cp.cos(th) * dy
            Y[:, :, 2] = Y[:, :, 2] + th
            X[bi] = Y
        idx = np.nonzero(kind == 12)[0]                           # region swap
        if len(idx):
            k = len(idx); bi = cp.asarray(idx); Y = X[bi]
            w_ = rng.uniform(2.0, max(2.5, L / 3), k); h_ = rng.uniform(2.0, max(2.5, L / 3), k)
            ax_ = cp.asarray((rng.uniform(0, 1, k) * (L - w_))[:, None]); ay_ = cp.asarray((rng.uniform(0, 1, k) * (L - h_))[:, None])
            bx_ = cp.asarray((rng.uniform(0, 1, k) * (L - w_))[:, None]); by_ = cp.asarray((rng.uniform(0, 1, k) * (L - h_))[:, None])
            wc, hc = cp.asarray(w_[:, None]), cp.asarray(h_[:, None])
            inA = (Y[:, :, 0] >= ax_) & (Y[:, :, 0] < ax_ + wc) & (Y[:, :, 1] >= ay_) & (Y[:, :, 1] < ay_ + hc)
            inB = (Y[:, :, 0] >= bx_) & (Y[:, :, 0] < bx_ + wc) & (Y[:, :, 1] >= by_) & (Y[:, :, 1] < by_ + hc)
            a_only, b_only = inA & ~inB, inB & ~inA
            Y[:, :, 0] = cp.where(a_only, Y[:, :, 0] + (bx_ - ax_), cp.where(b_only, Y[:, :, 0] + (ax_ - bx_), Y[:, :, 0]))
            Y[:, :, 1] = cp.where(a_only, Y[:, :, 1] + (by_ - ay_), cp.where(b_only, Y[:, :, 1] + (ay_ - by_), Y[:, :, 1]))
            X[bi] = Y
        return X

    def crossover(self, X, M, L):
        """pack_move.Crossover (simple_mate_location): replace the k squares nearest (Chebyshev) to a random point of the
        child by the k squares nearest to an independent random point of the mate, rotated by a random multiple of 90 deg,
        optionally mirrored, centroid onto the replaced squares' centroid; k ~ U[2, cross_ratio n]; count preserved"""
        cp, rng = self.cp, self.rng
        B, n, _ = X.shape
        if B == 0:
            return X
        k = rng.integers(2, max(2, int(self.a.cross_ratio * n)) + 1, size=B)
        s = L * np.sqrt(k / n)
        cc = cp.asarray(rng.random((B, 2)) * (L - s)[:, None] + (s / 2)[:, None])[:, None, :]
        mc = cp.asarray(rng.random((B, 2)) * (L - s)[:, None] + (s / 2)[:, None])[:, None, :]
        K = int(k.max())
        oc = cp.argsort(cp.abs(X[:, :, :2] - cc).max(-1), axis=1)[:, :K]
        om = cp.argsort(cp.abs(M[:, :, :2] - mc).max(-1), axis=1)[:, :K]
        valid = cp.arange(K)[None, :] < cp.asarray(k)[:, None]
        vf = valid.astype(X.dtype)[:, :, None]
        bi = cp.arange(B)[:, None]
        Pc, Pm = X[bi, oc], M[bi, om]
        cnt = vf.sum(1)
        cen_c = (Pc[:, :, :2] * vf).sum(1) / cnt
        cen_m = (Pm[:, :, :2] * vf).sum(1) / cnt
        dx = Pm[:, :, 0] - cen_m[:, 0:1]
        dy = Pm[:, :, 1] - cen_m[:, 1:2]
        th = Pm[:, :, 2]
        mir = cp.asarray(rng.random(B) < 0.5)[:, None]
        dy = cp.where(mir, -dy, dy)
        th = cp.where(mir, -th, th)
        r = cp.asarray(rng.integers(0, 4, B).astype(np.float64))[:, None] * (math.pi / 2)
        T = cp.stack([cen_c[:, 0:1] + cp.cos(r) * dx - cp.sin(r) * dy,
                      cen_c[:, 1:2] + cp.sin(r) * dx + cp.cos(r) * dy, th + r], -1)
        bb, jj = cp.nonzero(valid)
        X[bb, oc[bb, jj]] = T[bb, jj]
        return X

    # ---------------------------------------------------------------- islands
    def random_start(self, n, Lo, P_ours):
        """partly random starts (Cottaar's large-N mode: crystal core + random edge):
        'core': a perfect upright (K-m) x (K-m) grid in a random corner, the other squares at random positions and angles
        outside it; 'window': the current best packing with every square of a random w x w window re-scattered inside the window.
        Returns (L, P) with L = Lo + 0.02 (the island grows its box until relaxation nearly removes the overlaps)."""
        rng = self.rng
        K = math.isqrt(n)
        L = Lo + 0.02
        u = rng.random()
        if 0.2 <= u < 0.7:
            P_, lab_ = tess_start(n, L, rng, "block" if u < 0.45 else ("band" if u < 0.6 else "diag45"))
            return L, P_, lab_
        if u < 0.2:
            mode = "core"
            m = int(rng.integers(2, 6))
            c = max(1, K - m)
            g = np.array([(i + 0.5, j + 0.5, 0.0) for i in range(c) for j in range(c)])[:n]
            r = n - len(g)
            pts = []
            while len(pts) < r:
                q = rng.uniform(0.5, L - 0.5, (4 * r + 8, 2))
                q = q[(q[:, 0] > c) | (q[:, 1] > c)]
                pts += q.tolist()
            rest = np.column_stack([np.array(pts[:r]).reshape(-1, 2), rng.uniform(0, math.pi / 2, r)]) if r else \
                np.zeros((0, 3))
            P = np.vstack([g, rest])
            if rng.random() < 0.5:
                P[:, 0] = L - P[:, 0]
            if rng.random() < 0.5:
                P[:, 1] = L - P[:, 1]
        else:
            mode = "window"
            P = fit_box(P_ours, L)
            w = rng.uniform(3.0, max(3.5, K / 2))
            x0, y0 = rng.uniform(0, L - w, 2)
            inw = (P[:, 0] > x0) & (P[:, 0] < x0 + w) & (P[:, 1] > y0) & (P[:, 1] < y0 + w)
            k = int(inw.sum())
            P[inw, 0] = rng.uniform(x0 + 0.5, x0 + w - 0.5, k)
            P[inw, 1] = rng.uniform(y0 + 0.5, y0 + w - 0.5, k)
            P[inw, 2] = rng.uniform(0, math.pi / 2, k)
        return L, P, mode

    def new_island(self, n, seeds, k, sym, gen, rand=False, _try=0):
        """island from seed k at the seed's own (feasible) side: the soft shrink rule walks it down from there;
        rand=True: a partly random start (random_start) whose box grows until the relaxed population is near-feasible"""
        a, cp, rng = self.a, self.cp, self.rng
        if rand and not sym:
            Lo = seeds[0][0]
            L0, P0, mode = self.random_start(n, Lo, seeds[0][1])
            X = cp.asarray(np.repeat(P0[None], a.pop, 0)) + cp.random.standard_normal((a.pop, n, 3)) * 0.01
            d = dict(L=L0, X=X, E=cp.full(a.pop, cp.inf), E0=math.inf, ref=math.inf, last_imp=gen, born=gen, src=L0, sym=False,
                     seed=-1 if mode == "core" else -2, feas=0, shr=0, Lleg=math.inf, Pleg=None, back=0, lab=mode)
            self.relax_pop(d)
            thr = a.soft * n
            while d["E0"] > thr and d["L"] < Lo + 0.05:         # grow in 0.005 steps up to the best side + 0.05
                Lg = d["L"] + 0.005
                d["X"] = self.rescale(d["X"], d["L"], Lg)
                d["L"] = d["src"] = Lg
                self.relax_pop(d)
            if d["E0"] > thr:                                    # not near-feasible by the best side + 0.05 -> seed start instead
                return self.new_island(n, seeds, k, sym, gen, rand=False)
            d["Lleg"] = d["L"] + 1.0                             # nothing legal yet; the first legalization sets it
            return d
        L0, P0 = seeds[k % len(seeds)]
        s_ = 0                                                   # 0 / 1 C2 / 2 + r mirror
        if sym and getattr(a, "mirror_join", 0):                  # mirror island from a join seed
            jl_ = [j for j, l_ in enumerate(getattr(self, "seed_lab", None) or []) if ":join" in l_]
            if jl_:
                k = int(rng.choice(jl_)); L0, P0 = seeds[k % len(seeds)]
                sym = 2
        if sym:
            mir = True if getattr(a, "sym_kind", "both") == "mirror" else ((k % 2 == 0) if isinstance(sym, bool) else int(sym) >= 2)
            if mir and n >= 4:
                base, r_ = mirror_seed(P0, L0, rng); s_ = 2 + r_
            else:
                base = sym_seed(P0, L0, rng); s_ = 1
        else:
            base = fit_box(P0, L0)
        X = cp.asarray(np.repeat(base[None], a.pop, 0)) + cp.random.standard_normal((a.pop, n, 3)) * 0.002
        if s_:
            X = sym_any_avg(cp, X, L0, s_)
        sl_ = getattr(self, "seed_lab", None) or ["?"]
        d = dict(L=L0, X=X, E=cp.full(a.pop, cp.inf), E0=math.inf, ref=math.inf, last_imp=gen, born=gen, src=L0, sym=s_,
                 seed=k, feas=0, shr=0, Lleg=(L0 if (not s_ and self.legal_at(base, L0)) else L0 + 1.0), Pleg=None, back=0, lab=(("mir:" if s_ >= 2 else "sym:") if s_ else "") + sl_[k % len(sl_)])
        self.relax_pop(d)
        if getattr(a, "birth_screen", 0) > 0 and _try == 0:      # start far above the soft limit -> try other seeds
            best = d
            for _t in range(a.birth_tries):
                if not best["E0"] > a.birth_screen * a.soft * n:
                    break
                d2 = self.new_island(n, seeds, int(self.rng.integers(len(seeds))), sym, gen, rand=False, _try=1)
                if d2["E0"] < best["E0"]:
                    best = d2
            return best
        return d

    def residual_weights(self, P, L):
        """sampling weights for targeted moves: each square's deepest overlap with another square or the wall, spread to every
        square within 1.6 of it (the upright squares that block a tilted one count too); None if the packing is overlap-free"""
        P = np.asarray(P, float); n = len(P); q_ = math.pi / 2
        c, s_ = np.cos(P[:, 2]), np.sin(P[:, 2]); dd = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
        C = np.stack([P[:, None, 0] + dd[None, :, 0] * c[:, None] - dd[None, :, 1] * s_[:, None],
                      P[:, None, 1] + dd[None, :, 0] * s_[:, None] + dd[None, :, 1] * c[:, None]], -1)
        D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
        i, j = np.nonzero(np.triu(D < 1.415, 1)); pen = np.zeros(n)
        if len(i):
            ang = np.stack([P[i, 2], P[i, 2] + q_, P[j, 2], P[j, 2] + q_], 1); ax = np.stack([np.cos(ang), np.sin(ang)], -1)
            pa, pb = np.einsum("mkd,mcd->mkc", ax, C[i]), np.einsum("mkd,mcd->mkc", ax, C[j])
            pp = np.clip((np.minimum(pa.max(-1), pb.max(-1)) - np.maximum(pa.min(-1), pb.min(-1))).min(1), 0, None)
            np.maximum.at(pen, i, pp); np.maximum.at(pen, j, pp)
        wall = np.maximum(np.maximum(-C[..., 0].min(1), C[..., 0].max(1) - L), np.maximum(-C[..., 1].min(1), C[..., 1].max(1) - L))
        pen = np.maximum(pen, np.clip(wall, 0, None))
        if pen.max() <= 1e-7:
            return None
        w = np.where(D < 1.6, pen[None, :], 0.0).max(1)
        return self.cp.asarray(w / w.sum())

    def rescore(self, X, L):
        """energies of the given coordinates (a zero-step relaxation: nothing moves)"""
        _, E, _, _, _ = self.R32.run_stacked(X, L, L, steps=0, tol=1.5e-5, stall_window=self.a.stall32, device=True)
        return E

    def legal_at(self, P, L):
        try:
            P = np.asarray(P, float)
            return bool(min_gap(P) >= -1e-12 and side(normalize(P)) <= L + 1e-9)
        except Exception:  # noqa: BLE001
            return False

    def relax_pop(self, d):
        """re-relax the island population at its (new) box - Cottaar recomputes the cost after each h reduction"""
        cp, L = self.cp, d["L"]
        out, E, _, _, _ = self.R32.run_stacked(d["X"], L, L, steps=self.a.steps, tol=1.5e-5,
                                               stall_window=self.a.stall32, device=True)
        if d["sym"] and self.a.sym_post:
            out = sym_any_avg(cp, out, L, d["sym"])
            E = self.rescore(out, L)
        o = cp.argsort(E)
        d["X"], d["E"] = out[o], E[o].astype(cp.float64)
        d["E0"] = float(d["E"][0])

    def rescale(self, X, L_old, L_new):
        Y = X.copy()
        Y[..., :2] = 0.5 + (Y[..., :2] - 0.5) * ((L_new - 1.0) / (L_old - 1.0))
        return Y

    def select(self, Xa, Ea, L):
        """ELITE lowest energies, then lowest energy among those at L1 distance >= div from all selected (coarse
        occupancy descriptors), topped up by energy if the filter leaves too few.  Returns indices sorted by energy."""
        a, cp = self.a, self.cp
        order = cp.asnumpy(cp.argsort(Ea))
        D = cp.asnumpy(descriptors(cp, Xa, L)).astype(np.float32)
        keep = list(order[:a.elite])
        mind = np.full(len(D), np.inf, np.float32)
        for k in keep:
            mind = np.minimum(mind, np.abs(D - D[k]).sum(1))
        n_div = 0
        for j in order[a.elite:]:
            if len(keep) >= a.pop:
                break
            if mind[j] >= a.div:
                keep.append(int(j)); n_div += 1
                mind = np.minimum(mind, np.abs(D - D[j]).sum(1))
        if len(keep) < a.pop:
            ks = set(keep)
            keep += [int(j) for j in order if int(j) not in ks][:a.pop - len(keep)]
        keep = np.array(keep[:a.pop])
        Ek = cp.asnumpy(Ea)[keep]
        keep = keep[np.argsort(Ek, kind="stable")]
        Dk = D[keep]; nn = np.abs(Dk[:, None, :] - Dk[None, :, :]).sum(2); np.fill_diagonal(nn, np.inf)   # diversity
        self.last_div = (float(np.median(nn.min(1))), n_div / float(a.pop))   # share admitted by the diversity filter
        return cp.asarray(keep), D[keep[0]]

    def legalize(self, isl, n, Lo, gen):
        """Cottaar's final 'legalize' step, done periodically: each island champion (slightly overlapping at the island
        box) is relaxed at a ladder of boxes above it (FP32), the two smallest FP32-feasible are FP64-confirmed; the
        smallest confirmed box is the island's legal result -> candidate when better than the current best"""
        a, cp = self.a, self.cp
        rows, Ls, own = [], [], []
        for ii, d in enumerate(isl):
            ch = d["X"][0]
            for dl in a.ladder:
                Lk = d["L"] + dl
                if Lk < min(d["Lleg"], Lo) - 1e-12:
                    rows.append(self.rescale(ch, d["L"], Lk))
                    Ls.append(Lk)
                    own.append(ii)
        if not rows:
            return []
        Ls = np.array(Ls)
        out, _, mp, _, st = self.R32.run_stacked(cp.stack(rows), Ls, Ls, steps=3000, tol=1.5e-5, stall_window=300,
                                                 device=True)
        # rungs that stay slightly overlapping get weighted
        # rounds (per-square weights double on squares still overlapping) before giving up - more champions legalize
        # at the tighter rungs (A/B: +5..+9 points feasible where plain relaxation stalls)
        if self.RW is not None:
            mpn, stn = cp.asnumpy(mp), cp.asnumpy(st)
            cg = np.nonzero((stn != 1) & (mpn < 5e-3))[0]
            if len(cg):
                ci = cp.asarray(cg)
                Xr, Lr = out[ci], Ls[cg]
                wg = cp.ones((len(cg), Xr.shape[1]), cp.float32)
                for _r in range(5):
                    Xr, _, _, _, sr, pen = self.RW.run_w(Xr, Lr, Lr, wg, steps=300, tol=1.5e-5)
                    newly = cp.nonzero((sr == 1) & (st[ci] != 1))[0]
                    if len(newly):
                        out[ci[newly]] = Xr[newly]
                        st[ci[newly]] = 1
                    wg = cp.where(pen > 1.5e-5, cp.minimum(wg * 2.0, 1e3), cp.maximum(1.0, wg * 0.9)).astype(cp.float32)
        st = cp.asnumpy(st)
        own = np.array(own)
        conf = []
        for ii in np.unique(own):
            j = np.nonzero((own == ii) & (st == 1))[0]
            conf += list(j[np.argsort(Ls[j])][:2])
        if not conf:
            return []
        res = self.R64.run([(cp.asnumpy(out[int(j)]), float(Ls[j]), float(Ls[j])) for j in conf], steps=3000,
                           tol=1e-11, stall_window=300)
        got = []
        for r, j in zip(res, conf):
            ii = int(own[j])
            if r[4] == 1 and Ls[j] < isl[ii]["Lleg"] - 1e-12:
                isl[ii]["Lleg"], isl[ii]["Pleg"] = float(Ls[j]), r[0]
                got.append((ii, float(Ls[j]), r[0]))
        return got

    def write_cand(self, n, P, L, Lo):
        fn = os.path.join(ROOT, "runs", "cand", f"n{n:04d}_ga_{int(time.time() * 1000)}.npz")
        with open(fn + ".part", "wb") as fh:
            np.savez(fh, P=P, n=n, Lt=L, kind="ga" + TAG, L0=Lo)
        os.replace(fn + ".part", fn)

    # checkpoints
    def state_fn(self, n):
        return os.path.join(ROOT, "runs", "ga_state", f"n{n:04d}{self.a.state_tag}.npz")

    def save_state(self, n, isl, g_tot, found_tot, resets_tot):
        """the whole GA state of a puzzle: island populations (float32 = exact, the FP32 relaxer's own precision),
        energies, boxes, legal results and counters; resumed on the next visit or after a restart"""
        a, cp = self.a, self.cp
        I = len(isl)
        Pl = np.full((I, isl[0]["X"].shape[1], 3), np.nan)
        for i, d in enumerate(isl):
            if d["Pleg"] is not None:
                Pl[i] = d["Pleg"]
        f = self.state_fn(n)
        os.makedirs(os.path.dirname(f), exist_ok=True)
        with open(f + ".part", "wb") as fh:
            np.savez(fh, X=np.stack([cp.asnumpy(d["X"]).astype(np.float32) for d in isl]),
                     E=np.stack([cp.asnumpy(d["E"]) for d in isl]), Pleg=Pl,
                     sc=np.array([[d["L"], d["E0"], d["ref"], g_tot - d["last_imp"], d["src"], float(d["sym"]),
                                   d["seed"], d["feas"], d["shr"], d["Lleg"], d["back"]] for d in isl]),
                     meta=np.array([g_tot, found_tot, resets_tot, a.soft, I, a.pop, n]),
                     lab=np.array([str(d.get("lab", "?")) for d in isl]))
        os.replace(f + ".part", f)

    def load_state(self, n):
        """-> (islands, gens done, candidates found, resets) or None (no / incompatible checkpoint)"""
        a, cp = self.a, self.cp
        f = self.state_fn(n)
        if not os.path.exists(f):
            return None
        try:
            z = np.load(f)
            X, E, Pl, sc, meta = z["X"], z["E"], z["Pleg"], z["sc"], z["meta"]
            self._lab_loaded = [str(x) for x in z["lab"]] if "lab" in z.files else []
        except Exception:  # noqa: BLE001
            return None
        if X.shape[0] != a.islands or X.shape[1] != a.pop or X.shape[2] != n:
            return None
        g_tot = int(meta[0])
        isl = []
        for i in range(X.shape[0]):
            L, E0, ref, stall, src, sym, seed, feas, shr, Lleg, back = sc[i]
            isl.append(dict(L=float(L), X=cp.asarray(X[i].astype(np.float64)), E=cp.asarray(E[i]), E0=float(E0),
                            ref=float(ref), last_imp=g_tot - int(stall), src=float(src), sym=int(round(float(sym))), seed=int(seed),
                            feas=int(feas), shr=int(shr), Lleg=float(Lleg),
                            Pleg=None if np.isnan(Pl[i]).any() else Pl[i], back=int(back)))
        for d in isl:
            E_ = self.rescore(d["X"], d["L"]).astype(cp.float64); o_ = cp.argsort(E_)
            d["X"], d["E"] = d["X"][o_], E_[o_]; d["E0"] = float(d["E"][0])
        return isl, g_tot, int(meta[1]), int(meta[2])

    # ---------------------------------------------------------------- one puzzle
    def claimed_earlier(self, n):
        """True if the other GPU's process claimed puzzle n before this one did"""
        cld, tag = getattr(self, "cld", None), getattr(self, "mytag", None)
        if not cld or not tag:
            return False
        try:
            v0, t0 = open(os.path.join(cld, tag + ".txt")).read().split()[:2]
            if int(v0) != n:
                return False
            mine = float(t0); other = []
            for f_ in glob.glob(os.path.join(cld, "*.txt")):
                if os.path.basename(f_) != tag + ".txt":
                    v_, t_ = open(f_).read().split()[:2]
                    if int(v_) == n: other.append(float(t_))
            for l_ in open(os.path.join(ROOT, "runs", "ga_busy.txt")):
                v_, tg_, t_ = l_.split()[:3]
                if int(v_) == n and tg_ != tag: other.append(float(t_))
            return any(t_ < mine and time.time() - t_ < 9000 for t_ in other)
        except Exception:  # noqa: BLE001
            return False

    def still_top_n(self, n, Lo, leader, _c={}):               # cached 60 s
        now = time.time()
        if n in _c and now - _c[n][0] < 60: return _c[n][1]
        try:
            thr = float(open(os.path.join(ROOT, "runs", "top_n.txt")).read().split()[0])
            Lb = min(Lo, float(bank.load_index()[n]["L"]))
            v = bool(leader) and (Lb - leader) / math.sqrt(n) >= thr
        except Exception:  # noqa: BLE001
            v = False
        _c[n] = (now, v); return v

    MOVES = ["move", "jiggle_small", "jiggle_big", "cluster_small", "cluster_big", "translate", "twist", "wind", "row_slide",
             "band_reangle", "crossover", "region_mirror", "region_swap", "rotate45", "join4", "block_rotate", "arm_extend"]

    def run_puzzle(self, n, Lo, seeds, leader=None):
        self.mstat = np.zeros((17, 3), np.int64)
        a, cp, rng = self.a, self.cp, self.rng
        I, POP, OFF = a.islands, a.pop, a.offspring
        n_sym = int(round(a.sym_frac * I))
        st = self.load_state(n) if a.resume else None
        if st is not None and a.pop_cap and st[1] >= a.pop_cap:
            print(f"  n={n}: checkpoint at generation {st[1]} >= population cap {a.pop_cap} -> fresh population", flush=True)
            try: os.remove(self.state_fn(n))
            except OSError: pass
            st = None
        if st is not None:
            isl, g0, found0, resets = st
            for i_, d_ in enumerate(isl):
                d_["lab"] = self._lab_loaded[i_] if i_ < len(getattr(self, "_lab_loaded", [])) else "resumed"
            print(f"  n={n}: resumed at generation {g0} ({found0} candidates so far)", flush=True)
        else:
            n_rand = int(round(a.rand_frac * I))
            isl = [self.new_island(n, seeds, i, i >= I - n_sym, 0, rand=(0 < i and I - n_sym - n_rand <= i < I - n_sym)) for i in range(I)]
            g0, found0, resets = 0, 0, 0
        found, t0, gen_done = [], time.time(), 0
        src_found = []
        t_found = 0.0
        t_found_gen, capped = -10 ** 9, False
        top_at_start = bool(a.rotate_out) and not a.ns and self.still_top_n(n, Lo, leader)   # notebook: dynamic rotation
        Lo0, hist = Lo, [[] for _ in range(I)]
        rev = []                                                  # reset events
        thr = a.soft * n                                          # Cottaar: reduce_h_threshold * N_trees
        pack = None
        for gen in range(g0, g0 + a.gens):
            gen_done = gen + 1 - g0
            R = a.reset + int(0.1 * gen)                          # reset_check_generations (+ ratio * generation)
            key = [(d["L"], d["E0"]) for d in isl]
            best_isl = min(range(I), key=lambda i_: key[i_])      # lexicographic (box, energy): protected from resets
            champs = [(d["X"][0], d["L"], d["E0"]) for d in isl]
            prep_ = []                                                # all islands' children first, one batched relaxation
            for ii, d in enumerate(isl):
                L = d["L"]
                par = cp.asarray(rng.integers(POP, size=OFF))
                X = d["X"][par].copy()
                X0 = X.copy()
                nx = 0 if d["sym"] else int(round(a.cross * OFF))
                if nx:
                    # mates: own population (p_own) or ring neighbours' champions (<= mate_dist hops); champions better
                    # than the island's own are excluded until this island is half way to a reset (young islands develop)
                    stalled = gen - d["last_imp"] > R // 2
                    ext = [champs[(ii + s * h) % I] for h in range(1, a.mate_dist + 1) for s in (1, -1)
                           if (ii + s * h) % I != ii]
                    ext = [c for c in ext if stalled or not (c[1], c[2]) < (L, d["E0"])]
                    M = d["X"][cp.asarray(rng.integers(POP, size=nx))].copy()
                    if ext:
                        use = np.nonzero(rng.random(nx) >= a.p_own)[0]
                        for u in use:
                            c = ext[int(rng.integers(len(ext)))]
                            M[int(u)] = self.rescale(c[0], c[1], L)
                    X[:nx] = self.crossover(X[:nx], M, L)
                self.last_kinds = np.zeros(0, np.int64)
                if a.res_p > 0:
                    if gen % 5 == 0 or "resw" not in d:
                        d["resw"] = self.residual_weights(cp.asnumpy(d["X"][0]), L)
                    self._res_w = d["resw"]
                else:
                    self._res_w = None
                X[nx:] = self.mutate(X[nx:], L)
                kinds_ = np.concatenate([np.full(nx, 10, np.int64), np.asarray(self.last_kinds, np.int64)])   # 10 = crossover
                if d["sym"]:
                    X = sym_any_fix(cp, X, X0, L, d["sym"])
                X[:, :, 0] = cp.clip(X[:, :, 0], 0.5, L - 0.5)
                X[:, :, 1] = cp.clip(X[:, :, 1], 0.5, L - 0.5)
                # children whose energy is still > ECUT x the island's worst kept energy at a 75-step checkpoint
                # cannot make the selection -> the kernel stops them (A/B on 48 island-generations: selection identical
                # in 47, champion never worse, relax time -56 %)
                wk = float(d["E"].max())
                ecut = a.ecut * wk if a.ecut > 0 and math.isfinite(wk) and wk > 0 else None
                prep_.append((X, kinds_, L, ecut))
            ecs_ = [p_[3] for p_ in prep_]
            ec_all = cp.asarray(np.concatenate([np.full(len(p_[0]), p_[3] or 0.0) for p_ in prep_]), dtype=cp.float32)   # each child keeps its island's cut (sqga_t897)
            Xall = cp.concatenate([p_[0] for p_ in prep_])
            Wall = cp.asarray(np.concatenate([np.full(len(p_[0]), p_[2]) for p_ in prep_]))
            oA, EA, mA, _, sA = self.R32.run_stacked(Xall, Wall, Wall, steps=a.steps, tol=1.5e-5, stall_window=a.stall32,
                                                     device=True, ecut=ec_all)
            offs_ = np.cumsum([0] + [len(p_[0]) for p_ in prep_])
            for ii, d in enumerate(isl):
                X, kinds_, L, ecut = prep_[ii]
                sl_ = slice(int(offs_[ii]), int(offs_[ii + 1]))
                out, E, mp, st = oA[sl_], EA[sl_], mA[sl_], sA[sl_]
                if d["sym"] and a.sym_post:
                    out = sym_any_avg(cp, out, L, d["sym"])
                    E = self.rescore(out, L)
                Xa = cp.concatenate([d["X"], out])
                Ea = cp.concatenate([d["E"], E.astype(cp.float64)])
                E0_old_ = d["E0"]
                kk, _ = self.select(Xa, Ea, L)
                try:                                                  # move statistics
                    kkn = cp.asnumpy(kk) if hasattr(kk, "get") else np.asarray(kk)
                    P0_ = int(Xa.shape[0]) - len(kinds_)
                    ch_ = kkn[kkn >= P0_] - P0_
                    self.mstat[:, 0] += np.bincount(kinds_, minlength=17)[:17]
                    self.mstat[:, 1] += np.bincount(kinds_[ch_], minlength=17)[:17]
                    if kkn[0] >= P0_ and float(Ea[int(kkn[0])]) < E0_old_ * (1 - 1e-9):
                        self.mstat[int(kinds_[int(kkn[0]) - P0_]), 2] += 1
                except Exception:  # noqa: BLE001
                    pass
                d["div"] = self.last_div
                d["X"], d["E"] = Xa[kk], Ea[kk]
                d["E0"] = float(d["E"][0])
                if d["E0"] < 0.5 * d["ref"]:                     # improvement = energy halved (reset_check_threshold)
                    d["ref"], d["last_imp"] = d["E0"], gen
                # feasible offspring at a box better than the current best: FP64-confirm directly
                feas = cp.asnumpy(cp.nonzero(st == 1)[0])
                d["feas"] += len(feas)
                if len(feas) and L < Lo - 1e-9:
                    cand = feas[np.argsort(cp.asnumpy(mp[cp.asarray(feas)]))][:2]
                    res = self.R64.run([(cp.asnumpy(out[int(j)]), L, L) for j in cand], steps=3000, tol=1e-11,
                                       stall_window=300)
                    ok = [r[0] for r in res if r[4] == 1]
                    if ok:
                        self.write_cand(n, ok[0], L, Lo)
                        found.append(L)
                        t_found_gen = gen + 1
                        src_found.append(d.get("lab", "?"))
                        t_found = time.time()
                        d["Lleg"], d["Pleg"] = min(d["Lleg"], L), ok[0]
                        print(f"  n={n} gen {gen + 1} island {ii} ({d.get('lab', '?')}): CAND f {L - math.isqrt(n):.6f} "
                              f"(best {Lo - math.isqrt(n):.6f})", flush=True)
                        Lo = L
                # soft box schedule (pack_ga3 GASinglePopulation._score): champion energy below thr -> shrink the box
                # for the whole island, re-relax the population (faster steps while far below the threshold)
                if d["E0"] < thr:
                    step = a.shrink * (4.0 if d["E0"] < thr / 100 else 1.0)
                    if L - Lo > 0.01:                    # far above the best side (partly random starts): close 5 % of the gap
                        step = max(step, 0.05 * (L - Lo))
                    d["X"] = self.rescale(d["X"], L, L - step)
                    d["L"] = L - step
                    d["shr"] += 1
                    self.relax_pop(d)
                    d["ref"], d["last_imp"] = d["E0"], gen
            # periodic legalization of every island champion
            if gen % a.leg_every == a.leg_every - 1:
                for ii, Lg, P in self.legalize(isl, n, Lo, gen):
                    if Lg < Lo - 1e-9:
                        self.write_cand(n, P, Lg, Lo)
                        found.append(Lg)
                        src_found.append(isl[ii].get("lab", "?"))
                        t_found = time.time()
                        t_found_gen = gen + 1
                        print(f"  n={n} gen {gen + 1} island {ii} ({isl[ii].get('lab', '?')}): LEGAL CAND f {Lg - math.isqrt(n):.6f} "
                              f"(best {Lo - math.isqrt(n):.6f})", flush=True)
                        Lo = Lg
            # management: stalled islands (not the protected best) and duplicate champions -> reseed
            Dc = cp.asnumpy(descriptors(cp, cp.stack([d["X"][0] for d in isl]), max(d["L"] for d in isl)))
            for ii, d in enumerate(isl):
                if ii == best_isl:
                    continue
                dup = gen % 5 == 4 and any(abs(isl[jj]["L"] - d["L"]) < 1e-9 and (isl[jj]["L"], isl[jj]["E0"]) <=
                                           (d["L"], d["E0"]) and np.abs(Dc[jj] - Dc[ii]).sum() < 0.1 * a.div
                                           for jj in range(I) if jj != ii)
                if (not dup and gen - d["last_imp"] > R and d["sym"] and a.release_p > 0 and not d.get("released")
                        and math.isfinite(d["E0"]) and rng.random() < a.release_p):
                    plain = [jj for jj in range(I) if jj not in (ii, best_isl) and not isl[jj]["sym"]]
                    if plain:                                  # replaces the weakest free island; the symmetric parent goes on
                        jj = max(plain, key=lambda j_: (isl[j_]["L"], isl[j_]["E0"]))
                        Xr = d["X"].copy()
                        Xr[:, :, :2] += cp.random.standard_normal(Xr[:, :, :2].shape) * float(rng.uniform(0.002, 0.01))
                        Xr[:, :, 2] += cp.random.standard_normal(Xr[:, :, 2].shape) * math.radians(float(rng.uniform(0.2, 1.0)))
                        nd = dict(d); nd.update(X=Xr, sym=0, last_imp=gen, born=gen, feas=0, shr=0, lab="rel:" + str(d.get("lab", "?")))
                        nd.pop("resw", None); self.relax_pop(nd); isl[jj] = nd
                        d["released"] = True; d["last_imp"] = gen
                        rev.append([gen + 1, jj, "release", nd["E0"] if math.isfinite(nd["E0"]) else None, round(nd["L"] - Lo0, 7)])
                        continue
                if (a.eprune_mult > 0 and not dup and gen - d.get("born", -10 ** 9) >= a.eprune_age
                        and not d["E0"] <= a.eprune_mult * thr):      # energy far above the soft limit -> new start
                    resets += 1
                    rev.append([gen + 1, ii, "hopeless", d["E0"] if math.isfinite(d["E0"]) else None, round(d["L"] - Lo0, 7)])
                    isl[ii] = self.new_island(n, seeds, int(rng.integers(len(seeds))), bool(d["sym"]), gen,
                                              rand=bool(rng.random() < a.rand_frac))
                    continue
                if (a.prune_gap > 0 and not dup and gen - d.get("born", -10 ** 9) >= a.prune_age
                        and d["L"] - min(x["L"] for x in isl) > a.prune_gap):        # far behind the best island -> new start
                    resets += 1
                    rev.append([gen + 1, ii, "prune", d["E0"] if math.isfinite(d["E0"]) else None, round(d["L"] - Lo0, 7)])
                    isl[ii] = self.new_island(n, seeds, int(rng.integers(len(seeds))), bool(d["sym"]), gen,
                                              rand=bool(rng.random() < a.rand_frac))
                    continue
                if gen - d["last_imp"] > R or dup:
                    resets += 1
                    rev.append([gen + 1, ii, "dup" if dup else "stall", d["E0"] if math.isfinite(d["E0"]) else None, round(d["L"] - Lo0, 7)])
                    isl[ii] = self.new_island(n, seeds, int(rng.integers(len(seeds))), bool(d["sym"]), gen,   # reset -> mirror / C2 50:50
                                              rand=bool(rng.random() < a.rand_frac))
            for ii, d in enumerate(isl):
                # [gen, best energy, working box - best side, best legal box - best side]; whole run kept, thinned by 2 at 600
                hist[ii].append([gen + 1, d["E0"] if math.isfinite(d["E0"]) else None, round(d["L"] - Lo0, 7),
                                 round(d["Lleg"] - Lo0, 7)] + list(d.get("div", (None, None))))   # + diversity (nn L1, share)
                if len(hist[ii]) > 600:
                    hist[ii] = hist[ii][::2]
            if gen % a.live_pack == 0 or pack is None:
                pack = [np.round(cp.asnumpy(d["X"][0]), 9).tolist() for d in isl]
                pack_gen = gen + 1
            self.live(dict(n=n, K=math.isqrt(n), leader=leader, pack=pack, pack_gen=pack_gen, boxes=[d["L"] for d in isl],
                           f_ours=Lo0 - math.isqrt(n), Lo=Lo0, gen=gen + 1, t0=t0, t=time.time(), mode=f"soft {a.soft:g}",
                           found=len(found), resets=resets, nseeds=len(seeds), hist=hist,
                           islands=[dict(dL=d["L"] - Lo0, E=d["E0"] if math.isfinite(d["E0"]) else None,
                                         stall=gen - d["last_imp"], sym=d["sym"], feas=d["feas"], shr=d["shr"],
                                         seed=d["seed"], back=d["back"], Lf_dL=d["Lleg"] - Lo0,
                                         src_dL=d["src"] - Lo0) for d in isl]))
            if (gen + 1 - g0) % a.ckpt_every == 0:
                self.save_state(n, isl, gen + 1, found0 + len(found), resets)
            if gen % 20 == 19:
                print(f"  n={n} gen {gen + 1}: box-best " + " ".join(
                    f"{(d['L'] - Lo0) * 1e4:+.1f}{'s' if d['sym'] else ''}" for d in isl) + " e-4  legal-best " +
                    " ".join((f"{(d['Lleg'] - Lo0) * 1e4:+.1f}" if d['Lleg'] - Lo0 < 0.5 else "-") for d in isl) + f" e-4  found {len(found)} "
                    f"resets {resets} ({time.time() - t0:.0f}s)", flush=True)
            # keep going while the puzzle still yields candidates;
            # ran out); stop after minutes_per_puzzle once no candidate came in the last extend_min, or at max_minutes
            el = time.time() - t0
            if a.stop_after_find and found and not self.still_top_n(n, Lo, leader):
                try: thr = float(open(os.path.join(ROOT, "runs", "top_n.txt")).read().split()[0])
                except Exception: thr = None
                try: Lb_ = min(Lo, float(bank.load_index()[n]["L"]))
                except Exception: Lb_ = Lo
                gap_now = (Lb_ - leader) / math.sqrt(n) if leader else 0.0   # current best side (includes the LP polish)
                if thr is None or gap_now < thr:
                    print(f"  n={n}: rotate after find (gen {gen + 1}): gap {gap_now:.2e} < top-N threshold {thr}", flush=True); break
            if a.pop_cap and gen + 1 >= a.pop_cap and gen + 1 - t_found_gen > 1000:
                print(f"  n={n}: population cap {a.pop_cap} (gen {gen + 1}, last find gen {max(t_found_gen, 0)}) -> next visit starts fresh", flush=True)
                capped = True
                break
            if gen % 50 == 49 and top_at_start and not self.still_top_n(n, Lo, leader):   # notebook: dropped out of the top-N gaps
                print(f"  n={n}: no longer among the top-N gaps (gen {gen + 1}) -> next puzzle", flush=True)
                break
            if gen % 50 == 49 and not a.ns and self.claimed_earlier(n):     # another run claimed this puzzle first
                print(f"  n={n}: claimed earlier by another run -> yield (gen {gen + 1})", flush=True)
                break
            if os.path.exists(os.path.join(ROOT, "runs", "stop")):   # finish the visit (legalize, record), then exit
                print("[ga] stop file: closing the visit", flush=True)
                break
            if el > 60 * a.max_minutes or (el > 60 * a.minutes_per_puzzle and gen_done >= a.min_gens and
                                             time.time() - t_found > 60 * a.extend_min):
                if el <= 60 * a.max_minutes and not a.ns and a.ns_file and self.still_top_n(n, Lo, leader):   # stay while the puzzle is among the top-N gaps (max-minutes stays a hard limit)
                    if gen_done % 200 == 0: print(f"  n={n}: still top-N at gen {gen_done}, staying", flush=True)
                else:
                    break
        for ii, Lg, P in self.legalize(isl, n, Lo, gen_done):
            if Lg < Lo - 1e-9:
                self.write_cand(n, P, Lg, Lo)
                found.append(Lg)
                src_found.append(isl[ii].get("lab", "?"))
                Lo = Lg
        self.save_state(n, isl, g0 + gen_done, found0 + len(found), resets)
        if capped:                                                # next visit = fresh population
            try: os.remove(self.state_fn(n))
            except OSError: pass
        try:                                                      # per-puzzle trace for the GA viewer
            os.makedirs(os.path.join(ROOT, "runs", "live", "ga_trace"), exist_ok=True)
            with open(os.path.join(ROOT, "runs", "live", "ga_trace", f"n{n:04d}_{a.state_tag or 'x'}_{int(time.time())}.json"), "w") as fh:
                json.dump(dict(n=n, Lo=Lo0, leader=leader, gens=gen_done, found=found, resets=rev, hist=hist, div_threshold=a.div,
                               pop=a.pop, islands=a.islands, offspring=a.offspring, elite=a.elite, seeds=len(seeds),
                               champions=[np.round(cp.asnumpy(d["X"][0]), 6).tolist() for d in isl], boxes=[d["L"] for d in isl]), fh)
        except Exception as ex:  # noqa: BLE001
            print("[ga] trace not written:", ex, flush=True)
        return dict(n=n, gens=gen_done, gens_total=g0 + gen_done, resumed=g0 > 0, found_total=found0 + len(found), found=len(found), best_L=min(found) if found else None, resets=resets,
                    Lo=Lo0, gain_L=(Lo0 - min(found)) if found else 0.0, nseeds=len(seeds), mode=f"soft {a.soft:g}", capped=capped, move_stats={k: [int(v) for v in self.mstat[i]] for i, k in enumerate(self.MOVES)}, find_src=src_found, start_labs=[d.get("lab", "?") for d in isl],
                    best_E=[d["E0"] if math.isfinite(d["E0"]) else None for d in isl],
                    legal=[round(d["Lleg"], 7) for d in isl],
                    boxes=[round(d["L"], 6) for d in isl], sym=[d["sym"] for d in isl],
                    shrinks=[d["shr"] for d in isl], secs=round(time.time() - t0))


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-dirs", default="runs/nm_seeds,runs/compose_base")
    ap.add_argument("--ns-file", default="runs/sweep_ns.txt")
    ap.add_argument("--top", type=int, default=60, help="cycle over the top gaps")
    ap.add_argument("--keep-order", action="store_true", help="cycle in the ns-file order (pre-ranked by rank.py) instead of re-sorting by the leaderboard gap")
    ap.add_argument("--islands", type=int, default=8)
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--offspring", type=int, default=640)
    ap.add_argument("--elite", type=int, default=16)
    ap.add_argument("--cross", type=float, default=0.12, help="crossover share (Cottaar: weight 4 of 11)")
    ap.add_argument("--cross-ratio", type=float, default=0.3, help="max share of squares a crossover replaces")
    ap.add_argument("--p-own", type=float, default=0.7, help="mate from the own island (else ring neighbours)")
    ap.add_argument("--mate-dist", type=int, default=2, help="ring hops for external mates")
    ap.add_argument("--div", type=float, default=0.6, help="diversity threshold (L1 on descriptors)")
    ap.add_argument("--steps", type=int, default=300, help="L-BFGS steps per relaxation (Cottaar: 80 + 3 x 30)")
    ap.add_argument("--stall32", type=int, default=75)
    ap.add_argument("--ecut", type=float, default=1000.0, help="early exit at E > ECUT x worst kept energy (0 = off)")
    ap.add_argument("--reset", type=int, default=100, help="generations without halving the energy before a reset "
                                                         "(+ 0.1 x generation)")
    ap.add_argument("--soft", type=float, default=1e-8, help="shrink the island box when the champion energy < soft x n")
    ap.add_argument("--shrink", type=float, default=2e-4, help="box shrink step (x4 while far below the threshold)")
    ap.add_argument("--stop-after-find", action="store_true", help="end the visit after the first find")
    ap.add_argument("--min-gens", type=int, default=0, help="minimum generations per puzzle visit")
    ap.add_argument("--cool-miss", type=float, default=12.0, help="hours before revisiting a puzzle with no candidate")
    ap.add_argument("--cool-hit", type=float, default=1.0, help="hours before revisiting a productive puzzle")
    ap.add_argument("--ladder", default="0,1e-5,3e-5,1e-4,2e-4,5e-4,1e-3,2e-3,4e-3,8e-3",
                    help="legalization boxes above the island box")
    ap.add_argument("--leg-every", type=int, default=15)
    ap.add_argument("--gens", type=int, default=100000)
    ap.add_argument("--minutes-per-puzzle", type=float, default=30)
    ap.add_argument("--extend-min", type=float, default=5, help="continue while a candidate came in the last X min")
    ap.add_argument("--max-minutes", type=float, default=90)
    ap.add_argument("--resume", type=int, default=1, help="resume / checkpoint per-puzzle GA state (runs/ga_state)")
    ap.add_argument("--ckpt-every", type=int, default=50, help="generations between checkpoints")
    ap.add_argument("--state-tag", default="", help="suffix of the checkpoint file (several rings on one puzzle)")
    ap.add_argument("--first", default="", help="comma list of puzzles this process runs before its list")
    ap.add_argument("--live-pack", type=int, default=3, help="write champion packings to the live file every k gens")
    ap.add_argument("--rand-frac", type=float, default=0.0, help="share of new / reseeded islands with a partly random start")
    ap.add_argument("--sym-frac", type=float, default=0.125, help="share of islands constrained to 180 deg symmetry")
    ap.add_argument("--ns", default="", help="comma list overriding --ns-file")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--sym-kind", default="both", help="both = mirror and 180-degree islands alternate; mirror = all symmetric islands mirror across the diagonal")
    ap.add_argument("--mirror-join", type=int, default=0, help="symmetric islands = mirror islands from join seeds")
    ap.add_argument("--moves-off", default="0,5,7", help="move kinds never drawn (0 move-random, 5 translate)")
    ap.add_argument("--rotate-out", type=int, default=0, help="notebook: leave a puzzle (checked every 50 generations) once its gap drops below the top-N threshold of runs/top_n.txt")
    ap.add_argument("--pop-cap", type=int, default=3000, help="generations per population (0 = off)")
    ap.add_argument("--sq-moves", type=int, default=0, help="+ wind / row slide / band re-angle moves")
    ap.add_argument("--nbr-seeds", type=int, default=3, help="seeds per neighbour packing (n+1 minus 1, n+2 minus 2)")
    ap.add_argument("--eprune-mult", type=float, default=0.0, help="new start for islands whose energy is above this x the soft limit ...")
    ap.add_argument("--eprune-age", type=int, default=200, help="... once they are at least this many generations old")
    ap.add_argument("--birth-screen", type=float, default=0.0, help="new island above this x the soft limit after its first relaxation -> draw other seeds")
    ap.add_argument("--birth-tries", type=int, default=4)
    ap.add_argument("--move-weights", default="", help="kind:weight,... move probabilities (empty = equal)")
    ap.add_argument("--prune-gap", type=float, default=0.0, help="reset islands whose box is more than this above the best island")
    ap.add_argument("--prune-age", type=int, default=100, help="... once they are at least this many generations old")
    ap.add_argument("--res-p", type=float, default=0.0, help="share of square choices aimed at overlaps of the island's best packing")
    ap.add_argument("--release-p", type=float, default=0.0, help="probability that a stalled symmetric island is released into a free one")
    ap.add_argument("--sym-post", type=int, default=0, help="1 = project symmetric islands back onto the symmetry after relaxing")
    ap.add_argument("--part", default="0/1", help="k/m: this process takes every m-th puzzle of the gap order")
    return ap


def main():
    a = build_parser().parse_args()
    a.ladder = [float(v) for v in a.ladder.split(",")]
    import cupy as cp
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "sqga")); from gpu import Relaxer2Fast, Relaxer64Fast
    rng = np.random.default_rng(int(time.time() * 1000) % (1 << 31))
    cp.random.seed(int(time.time() * 1000) % (1 << 31))
    ga = GA(a, cp, Relaxer2Fast(), Relaxer64Fast(), rng)
    log = os.path.join(ROOT, "runs", "live", "ga.jsonl")
    k_, m_ = (int(v) for v in a.part.split("/"))
    VIS = {}                                                      # n -> (last visit t, found)
    try:
        for l_ in open(log):
            r_ = json.loads(l_); VIS[int(r_["n"])] = (float(r_.get("t", 0)), int(r_.get("found", 0) or 0))
    except Exception:  # noqa: BLE001
        pass
    CLD = os.path.join(ROOT, "runs", "ga_claims"); os.makedirs(CLD, exist_ok=True)
    MYTAG = a.state_tag or "none"
    ga.cld, ga.mytag = CLD, MYTAG
    def claim(n_):
        open(os.path.join(CLD, MYTAG + ".tmp"), "w").write(f"{n_} {time.time():.0f}\n"); os.replace(os.path.join(CLD, MYTAG + ".tmp"), os.path.join(CLD, MYTAG + ".txt"))
    def busy_other():
        b = set(); now__ = time.time()
        for f_ in glob.glob(os.path.join(CLD, "*.txt")):
            if os.path.basename(f_) == MYTAG + ".txt": continue
            try:
                v_, t_ = open(f_).read().split()[:2]
                if int(v_) >= 0 and now__ - float(t_) < 9000: b.add(int(v_))
            except Exception: pass  # noqa: BLE001
        try:
            for l__ in open(os.path.join(ROOT, "runs", "ga_busy.txt")):
                v_, tg_, t_ = l__.split()[:3]
                if tg_ != MYTAG and now__ - float(t_) < 9000: b.add(int(v_))
        except Exception: pass  # noqa: BLE001
        return b
    while True:
        if os.path.exists(os.path.join(ROOT, "runs", "stop")):   # notebook: stop also while idle
            print("[ga] stop file (idle)", flush=True); sys.exit(0)
        try:
            ns = ([int(v) for v in a.ns.split(",")] if a.ns else
                  [int(v) for v in open(os.path.join(ROOT, a.ns_file)).read().split()][:a.top])
        except Exception:  # noqa: BLE001
            time.sleep(60)
            continue
        lb = {int(r["n"]): r for r in csv.DictReader(open(os.path.join(ROOT, "data", "local_leaderboard.csv")))}
        if not a.ns:
            if not a.keep_order:
                ns.sort(key=lambda n: -float(lb[n]["delta_score"]) if n in lb else 0)
            ns = ns[k_::m_]
        if a.first:
            fst = [int(v) for v in a.first.split(",")]
            ns = fst + [v for v in ns if v not in fst]
            a.first = ""                                 # only on the first pass
        now_ = time.time()
        ns = [v for v in ns if now_ - VIS.get(v, (0, 0))[0] > 3600 * (a.cool_hit if VIS.get(v, (0, 0))[1] else a.cool_miss)]
        if not ns:
            time.sleep(10)
            continue
        bz = busy_other()
        for n in ns:
            if n in bz:
                continue
            idx = bank.load_index()
            if n not in idx:
                continue
            claim(n)
            Lo = idx[n]["L"]
            seeds = [(Lo, np.asarray(bank.load(n), float))]
            lab = {id(seeds[0][1]): "best"}                       # start labels
            for dname in [x for x in a.seed_dirs.split(",") if x]:
                for f in sorted(glob.glob(os.path.join(ROOT, dname, f"n{n:04d}_*.npz")), key=os.path.getmtime)[-12:]:
                    try:
                        z = np.load(f)
                        P = np.asarray(z["P"], float)
                        if P.shape == (n, 3):
                            Ls_ = side(normalize(P))
                            if min_gap(P) < -1e-9:                 # overlapping template -> the best side
                                Ls_ = max(Ls_, Lo) + 1e-7 * len(seeds)
                            seeds.append((Ls_, P))
                            lab[id(P)] = os.path.basename(dname) + ":" + os.path.basename(f)[6:].split("_")[0].replace(".npz", "")
                    except Exception:  # noqa: BLE001
                        pass
            # the best packing first; then the closest seeds above it, one per distinct side (copies are dropped)
            uniq, sides = [seeds[0]], {round(Lo, 7)}
            for sd in sorted(seeds[1:], key=lambda s: s[0]):
                if round(sd[0], 7) not in sides:
                    sides.add(round(sd[0], 7))
                    uniq.append(sd)
            # Cottaar's modes 4/5 ("seed from the N+1 solution"): the n+1 / n+2 packings with 1 / 2 random squares
            # removed - feasible for n at their own (larger) side, with a hole the GA can redistribute; interleaved
            # with the file seeds so the first islands get both kinds
            nb = []
            for m, drop in ((n + 1, 1), (n + 2, 2)):
                if a.nbr_seeds and m in idx:
                    Pm = np.asarray(bank.load(m), float)
                    for _ in range(a.nbr_seeds):
                        keep = np.sort(rng.choice(m, m - drop, replace=False))
                        Pk = Pm[keep]; nb.append((side(normalize(Pk)), Pk)); lab[id(Pk)] = f"n+{drop}"
            rest = uniq[1:]
            seeds = [uniq[0]] + [x for pair in zip(nb, rest) for x in pair] + nb[len(rest):] + rest[len(nb):]
            for m, drop in ((n + 3, 3), (n + 4, 4)):                 # reset pool
                if a.nbr_seeds and m in idx:
                    Pm = np.asarray(bank.load(m), float)
                    for _ in range(a.nbr_seeds):
                        keep = np.sort(rng.choice(m, m - drop, replace=False)); Pk = Pm[keep]
                        seeds.append((side(normalize(Pk)), Pk)); lab[id(Pk)] = f"n+{drop}"
            print(f"GA n={n}: best f {Lo - math.isqrt(n):.5f}, {len(seeds)} seeds, soft {a.soft:g}", flush=True)
            ga.seed_lab = [lab.get(id(P_), "?") for _, P_ in seeds]
            rec = ga.run_puzzle(n, Lo, seeds, leader=float(lb[n]["best_L"]) if n in lb and lb[n].get("best_L") else None)
            rec["t"] = time.time()
            rec["part"] = a.part
            rec["tag"], rec["sq_moves"] = a.state_tag, a.sq_moves
            with open(log, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
            VIS[n] = (rec["t"], int(rec.get("found", 0) or 0))
            claim(-1)
            break                                             # re-read the ranked list
        else:
            time.sleep(60)                                    # every listed puzzle is busy on the other GPU
        if a.once:
            break


if __name__ == "__main__":
    main()