"""Host wrapper for relax.cu (CuPy RawModule).  One process per GPU."""
from __future__ import annotations

import os
import numpy as np
import cupy as cp

_SRC = open(os.path.join(os.path.dirname(__file__), "relax.cu")).read()
MAXNB = 28
MHIST = 8
_mods = {}


def _module(real):
    key = (cp.cuda.Device().id, real)
    if key not in _mods:
        opts = ["--std=c++17", f"-DREAL={real}"]
        if real == "float":
            opts.append("--use_fast_math")
        if os.environ.get("SQ_LINEINFO"):
            opts.append("-lineinfo")  # source-level attribution in Nsight Compute
        _mods[key] = cp.RawModule(code=_SRC, options=tuple(opts), name_expressions=["relax", "energy"])
    return _mods[key]


def _threads(n):
    t = 32
    while t < n and t < 256:
        t *= 2
    return t


class Relaxer:
    """Relax batches of islands.  Each island: (P[n,3] in container frame [0,W]x[0,H], W, H)."""

    def __init__(self, real="float"):
        self.real = real
        self.dt = np.float32 if real == "float" else np.float64
        self.mod = _module(real)
        self.f_relax = self.mod.get_function("relax")
        self.f_energy = self.mod.get_function("energy")

    def _pack(self, islands):
        ns = np.array([len(p) for p, _, _ in islands], np.int64)
        offs = np.concatenate([[0], np.cumsum(ns)[:-1]])
        sumn = int(ns.sum())
        Q = np.empty((sumn, 3), np.float64)
        wh = np.empty((len(islands), 2), np.float64)
        for k, (p, W, H) in enumerate(islands):
            o = offs[k]
            Q[o:o + len(p), 0] = p[:, 0] - 0.5 * W
            Q[o:o + len(p), 1] = p[:, 1] - 0.5 * H
            Q[o:o + len(p), 2] = p[:, 2]
            wh[k] = (W, H)
        return ns, offs, sumn, Q, wh

    def run(self, islands, steps=2000, tol=1e-5, wallw=4.0, stall_window=200, stream=None, concurrent=True):
        """Returns list of (P_out[n,3] container frame, E, maxpen, iters, status).

        concurrent: launch the thread-count groups on their own non-blocking streams (the ncu v3 profile on the 3090
        showed a serial FP64 group of 11 blocks on 82 SMs - most SMs idle while groups run one after another)."""
        if not islands:
            return []
        ns, offs, sumn, Q, wh = self._pack(islands)
        B = len(islands)
        dt = self.dt
        dQ = cp.asarray(Q.astype(dt).ravel())
        dwh = cp.asarray(wh.astype(dt).ravel())
        work = cp.empty(15 * sumn, dt)
        hist = cp.empty(6 * MHIST * sumn, dt)
        nbr = cp.empty(MAXNB * sumn, cp.int32)
        nnb = cp.empty(sumn, cp.int32)
        ref = cp.empty(2 * sumn, dt)
        out = cp.zeros(4 * B, dt)
        # group islands by thread count so small islands do not waste lanes
        thr = np.array([_threads(n) for n in ns])
        smem = 66 * np.dtype(dt).itemsize
        groups = []
        for t in np.unique(thr):
            sel = np.nonzero(thr == t)[0]
            meta = np.stack([ns[sel], offs[sel]], 1).astype(np.int32).ravel()
            # each CTA reads meta/wh/out by blockIdx -> launch a view per group
            groups.append((int(t), sel, cp.asarray(meta), cp.asarray(wh[sel].astype(dt).ravel()), cp.zeros(4 * len(sel), dt)))
        if concurrent:
            cp.cuda.Device().synchronize()     # inputs (default stream) complete before the non-blocking streams start
        streams = []
        for t, sel, dmeta, dwh_g, out_g in groups:
            st = cp.cuda.Stream(non_blocking=True) if concurrent else cp.cuda.get_current_stream()
            with st:
                self.f_relax((len(sel),), (t,),
                             (dQ, dmeta, dwh_g, work, hist, nbr, nnb, ref, out_g, np.int32(steps),
                              dt(tol), dt(wallw), np.int32(stall_window)), shared_mem=smem)
            streams.append(st)
        for st in streams:
            st.synchronize()
        for t, sel, dmeta, dwh_g, out_g in groups:
            out.reshape(B, 4)[cp.asarray(sel)] = out_g.reshape(-1, 4)
        Qo = cp.asnumpy(dQ).astype(np.float64).reshape(-1, 3)
        o = cp.asnumpy(out).astype(np.float64).reshape(B, 4)
        res = []
        for k, (p, W, H) in enumerate(islands):
            P = Qo[offs[k]:offs[k] + ns[k]].copy()
            P[:, 0] += 0.5 * W
            P[:, 1] += 0.5 * H
            res.append((P, o[k, 0], o[k, 1], int(o[k, 2]), int(o[k, 3])))
        return res

    def energy(self, islands, wallw=4.0):
        ns, offs, sumn, Q, wh = self._pack(islands)
        B = len(islands)
        dt = self.dt
        dQ = cp.asarray(Q.astype(dt).ravel())
        G = cp.zeros(3 * sumn, dt)
        nbr = cp.empty(MAXNB * sumn, cp.int32)
        nnb = cp.empty(sumn, cp.int32)
        ref = cp.empty(2 * sumn, dt)
        out = cp.zeros(2 * B, dt)
        meta = cp.asarray(np.stack([ns, offs], 1).astype(np.int32).ravel())
        self.f_energy((B,), (int(_threads(ns.max())),),
                      (dQ, meta, cp.asarray(wh.astype(dt).ravel()), G, nbr, nnb, ref, out, dt(wallw)),
                      shared_mem=66 * np.dtype(dt).itemsize)
        Gn = cp.asnumpy(G).astype(np.float64).reshape(-1, 3)
        o = cp.asnumpy(out).astype(np.float64).reshape(B, 2)
        return o, [Gn[offs[k]:offs[k] + ns[k]] for k in range(B)]


def energy_ref(p, W, H, wallw=4.0):
    """Numpy reference energy (container frame [0,W]x[0,H])."""
    from .core import pair_list, pair_sep
    E = 0.0
    h = 0.5 * (np.abs(np.cos(p[:, 2])) + np.abs(np.sin(p[:, 2])))
    for v in (h - p[:, 0], p[:, 0] + h - W, h - p[:, 1], p[:, 1] + h - H):
        E += wallw * np.sum(np.maximum(v, 0) ** 2)
    I, J = pair_list(p, 1.4142136)
    if len(I):
        sep = pair_sep(p, I, J)[0]
        E += np.sum(np.maximum(-sep, 0) ** 2)
    return E


PHASE_DT = np.dtype([("steps", "<i4"), ("r0", "<f4"), ("r1", "<f4"), ("rpow", "<f4"), ("mu0", "<f4"), ("mu1", "<f4"),
                     ("noise0", "<f4"), ("noise1", "<f4"), ("move", "<f4"), ("kp0", "<f4"), ("kp1", "<f4"),
                     ("lr", "<f4")])


# ----------------------------------------------------------------------------- relax2 (register-resident L-BFGS)
_R2SRC = open(os.path.join(os.path.dirname(__file__), "relax2.cu")).read()


def _spt(n):
    return 1 if n <= 512 else 2


def _bd2(n, coarse=True):
    m = (n + _spt(n) - 1) // _spt(n)
    if coarse:   # few, large launches (keeps every SM fed); idle lanes are cheaper than idle SMs
        return 64 if m <= 64 else 128 if m <= 128 else 256 if m <= 256 else 512
    return max(32, min(512, ((m + 31) // 32) * 32))


class Relaxer2:
    """FP32 relax with relax2.cu.  Same interface as Relaxer.run.  hist='float' or 'bf16'."""

    def __init__(self, hist="float", coarse=True):
        self.hist = hist
        self.coarse = coarse
        self.fns = {}
        self.nsm = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["multiProcessorCount"]

    def _fn(self, spt):
        key = (cp.cuda.Device().id, "relax2", spt, self.hist)
        if key not in _mods:
            opts = ["--std=c++17", "--use_fast_math", f"-DSPT={spt}"]
            if self.hist == "bf16":
                opts.append("-DHIST_BF16")
            if os.environ.get("SQ_LINEINFO"):
                opts.append("-lineinfo")
            _mods[key] = cp.RawModule(code=_R2SRC, options=tuple(opts), name_expressions=["relax2"])
        return _mods[key].get_function("relax2")

    def run(self, islands, steps=2000, tol=1e-5, wallw=4.0, stall_window=200):
        if not islands:
            return []
        B = len(islands)
        ns = np.array([len(p) for p, _, _ in islands], np.int64)
        offs = np.concatenate([[0], np.cumsum(ns)[:-1]])
        sumn = int(ns.sum())
        Q = np.empty((sumn, 3), np.float32)
        wh = np.empty((B, 2), np.float32)
        for k, (p, W, H) in enumerate(islands):
            o = offs[k]
            Q[o:o + ns[k], 0] = p[:, 0] - 0.5 * W
            Q[o:o + ns[k], 1] = p[:, 1] - 0.5 * H
            Q[o:o + ns[k], 2] = p[:, 2]
            wh[k] = (W, H)
        dQ = cp.asarray(Q.ravel())
        hdt = cp.float32 if self.hist == "float" else cp.uint16
        hist = cp.empty(6 * MHIST * sumn, hdt)
        nbr = cp.empty(MAXNB * sumn, cp.uint16)
        out = cp.zeros(4 * B, cp.float32)
        bds = np.array([_bd2(n, self.coarse) for n in ns])
        spts = np.array([_spt(n) for n in ns])
        streams, keep = [], []
        # 1) all inputs are created on the default stream ...
        for key in sorted(set(zip(spts.tolist(), bds.tolist()))):
            sel = np.nonzero((spts == key[0]) & (bds == key[1]))[0]
            sel = sel[np.argsort(-ns[sel], kind="stable")]          # largest first
            meta = cp.asarray(np.stack([ns[sel], offs[sel]], 1).astype(np.int32).ravel())
            dwh = cp.asarray(wh[sel].ravel())
            og = cp.zeros(4 * len(sel), cp.float32)
            cnt = cp.zeros(1, cp.int32)
            keep.append((sel, og, meta, dwh, cnt, key))
        # 2) ... and must be complete before kernels on non-blocking streams (which do not order with it) start
        cp.cuda.Device().synchronize()
        for sel, og, meta, dwh, cnt, key in keep:
            per_sm = max(1, min(16, 2048 // key[1]))
            grid = int(min(len(sel), self.nsm * per_sm))
            smem = 4 * int(ns[sel].max()) * 4
            st = cp.cuda.Stream(non_blocking=True)
            fn = self._fn(key[0])
            with st:
                fn((grid,), (int(key[1]),), (dQ, meta, dwh, hist, nbr, og, cnt, np.int32(len(sel)), np.int32(steps),
                                             np.float32(tol), np.float32(wallw), np.int32(stall_window)),
                   shared_mem=smem)
            streams.append(st)
        for st in streams:
            st.synchronize()
        o = np.zeros((B, 4))
        for sel, og, *_ in keep:
            o[sel] = cp.asnumpy(og).reshape(-1, 4)
        Qo = cp.asnumpy(dQ).astype(np.float64).reshape(-1, 3)
        res = []
        for k, (p, W, H) in enumerate(islands):
            P = Qo[offs[k]:offs[k] + ns[k]].copy()
            P[:, 0] += 0.5 * W
            P[:, 1] += 0.5 * H
            res.append((P, o[k, 0], o[k, 1], int(o[k, 2]), int(o[k, 3])))
        return res

    def _ecut_arr(self, B):
        e = getattr(self, "_ecut", 0.0)
        if isinstance(e, (int, float)): return cp.full(B, float(e), cp.float32)
        return cp.asarray(e, dtype=cp.float32).reshape(-1)

    def run_stacked(self, P, W, H, steps=2000, tol=1e-5, wallw=4.0, stall_window=200, device=None, ecut=0.0):
        """Same-n batch without per-island Python (run()'s per-island pack/unpack loops cost ~1.3 s
        per 65k-island round).  P: (B, n, 3) float64 container-frame positions, numpy or cupy; W, H: scalars or (B,).
        Returns (P_out (B, n, 3) float64, E (B,), maxpen (B,), iters (B,) int64, status (B,) int64) with values
        bit-identical to run() on the same islands (same float64 -> float32 conversion and half-box shift, same kernel
        and launch configuration; the islands are independent of each other inside a launch).  device: return cupy
        arrays (default: when P is a cupy array) instead of numpy - no host round trip for GPU-resident feeders.
        Relaxer2 and Relaxer2Fast only."""
        if type(self) not in (Relaxer2, Relaxer2Fast):
            raise NotImplementedError(f"run_stacked: {type(self).__name__}")
        if device is None:
            device = isinstance(P, cp.ndarray)
        dP = cp.asarray(P, dtype=cp.float64)
        if dP.ndim != 3 or dP.shape[2] != 3:
            raise ValueError("P must be (B, n, 3)")
        B, n = int(dP.shape[0]), int(dP.shape[1])
        if B == 0:
            z = cp.zeros(0) if device else np.zeros(0)
            return (dP.reshape(0, n, 3) if device else np.zeros((0, n, 3))), z, z, z.astype(np.int64), z.astype(np.int64)
        Wd = cp.broadcast_to(cp.asarray(W, dtype=cp.float64).reshape(-1), (B,))
        Hd = cp.broadcast_to(cp.asarray(H, dtype=cp.float64).reshape(-1), (B,))
        dQ = cp.empty((B, n, 3), cp.float32)          # run(): float64 x - 0.5 W rounded once to float32 (IEEE: GPU = CPU)
        dQ[:, :, 0] = (dP[:, :, 0] - (0.5 * Wd)[:, None]).astype(cp.float32)
        dQ[:, :, 1] = (dP[:, :, 1] - (0.5 * Hd)[:, None]).astype(cp.float32)
        dQ[:, :, 2] = dP[:, :, 2].astype(cp.float32)
        dwh = cp.stack([Wd, Hd], 1).astype(cp.float32).ravel()
        meta = cp.stack([cp.full(B, n, cp.int32), (cp.arange(B, dtype=cp.int32) * n)], 1).ravel()
        og = cp.zeros(4 * B, cp.float32)
        self._ecut = ecut if ecut is not None else 0.0   # early cut: scalar or per-packing (B,)
        self._stacked_launch(dQ.ravel(), meta, dwh, og, B, n, steps, tol, wallw, stall_window)
        self._ecut = 0.0
        dO = cp.empty((B, n, 3), cp.float64)          # run(): float32 -> float64 (exact), then + 0.5 W in float64
        dO[:, :, 0] = dQ[:, :, 0].astype(cp.float64) + (0.5 * Wd)[:, None]
        dO[:, :, 1] = dQ[:, :, 1].astype(cp.float64) + (0.5 * Hd)[:, None]
        dO[:, :, 2] = dQ[:, :, 2].astype(cp.float64)
        o = og.reshape(B, 4).astype(cp.float64)
        r = (dO, o[:, 0], o[:, 1], o[:, 2].astype(cp.int64), o[:, 3].astype(cp.int64))
        return r if device else tuple(cp.asnumpy(x) for x in r)

    def _stacked_launch(self, dQ, meta, dwh, og, B, n, steps, tol, wallw, stall_window):
        """run()'s launch for one group of B islands of n squares (Relaxer2: relax2.cu)"""
        spt, bd = _spt(n), _bd2(n, self.coarse)
        hdt = cp.float32 if self.hist == "float" else cp.uint16
        hist = cp.empty(6 * MHIST * B * n, hdt)
        nbr = cp.empty(MAXNB * B * n, cp.uint16)
        cnt = cp.zeros(1, cp.int32)
        per_sm = max(1, min(16, 2048 // bd))
        self._fn(spt)((int(min(B, self.nsm * per_sm)),), (int(bd),),
                      (dQ, meta, dwh, hist, nbr, og, cnt, np.int32(B), np.int32(steps), np.float32(tol),
                       np.float32(wallw), np.int32(stall_window)), shared_mem=4 * n * 4)


PCAP = 16


# ----------------------------------------------------------------------------- relax2f (result-identical fast relax2)
_R2FSRC = open(os.path.join(os.path.dirname(__file__), "relax2f.cu")).read()

# per launch group (spt, blockDim): (relax2f.cu switches, CTAs per SM, __launch_bounds__ min blocks).  Each entry was
# checked bit-identical against Relaxer2 on captured GA batches - re-check after any
# change: CUDA's code generator decides some FMA contractions, so a different build can round differently.
R2F_DEFAULT = (("PREFETCH", "FASTRED"), None, 1)
R2F_CFG = {
    (2, 512): (("SHIST", "PREFETCH", "FASTRED", "SMEMNBR"), 1, 1),   # n 513..1000: ~100 KB smem / CTA (nbr + history)
    (1, 512): (("SHIST", "PREFETCH", "FASTRED"), 2, 2),     # n 257..512: 2 CTAs / SM (64 regs), ~49 KB smem each
}
# per compute capability overrides of R2F_CFG (used when Relaxer2Fast(cfg=None); other GPUs keep R2F_CFG).  sm_120 (RTX 5090):
# the 96 MB L2 holds the history of every resident island, so the smem
# history ring (SHIST) no longer pays; neighbour lists in smem (SMEMNBR) do.  Groups alone: (2,512) 216 -> 210 ms,
# (1,512) 86.5 -> 79.8 ms; bit-identical to Relaxer2 on both captured batches.  SQ_ARCH_CFG=0 disables these tables.
R2F_CFG_ARCH = {
    (12, 0): {
        (2, 512): (("PREFETCH", "FASTRED", "SMEMNBR"), 1, 1),
        (1, 512): (("PREFETCH", "FASTRED", "SMEMNBR"), 2, 2),
    },
}


R2F_ORDER_ARCH = {(12, 0): "desc"}       # Relaxer2Fast(order=None) default per compute capability (else "asc")


def _cc():
    p = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    return (int(p["major"]), int(p["minor"]))


def _arch_tables():
    return os.environ.get("SQ_ARCH_CFG", "1") != "0"


class Relaxer2Fast(Relaxer2):
    """Drop-in for Relaxer2("float"): same call, bit-identical results.  relax2f.cu kernels configured per launch group
    (cfg, default R2F_CFG / R2F_DEFAULT) + host: "gpu" (float64 <-> float32 conversion and the half-box shift on the
    GPU, persistent pinned staging buffers) or "orig" (Relaxer2's per-island numpy loops)."""

    SMEM_STATIC = 1024                 # bound on relax2f's static smem (reduction slots, rho/alph, queue head)

    def __init__(self, cfg=None, default=R2F_DEFAULT, host="gpu", coarse=True, defs=(), order=None):
        super().__init__("float", coarse)
        arch = cfg is None and _arch_tables()        # per compute capability tables (sm_86 and others: none -> R2F_CFG)
        if arch:
            cfg = R2F_CFG_ARCH.get(_cc())
        self.cfg = dict(R2F_CFG if cfg is None else cfg)
        p = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)     # RTX 3090: 102400, 101376, 1024
        self.SMEM_SM, self.SMEM_BLOCK_MAX = p["sharedMemPerMultiprocessor"], p["sharedMemPerBlockOptin"]
        self.SMEM_RESERVED = p.get("reservedSharedMemPerBlock", 1024)
        if cfg is None and self.SMEM_BLOCK_MAX < 99 * 1024:   # R2F_CFG is sized for sm_86 (99 KB per CTA)
            self.cfg = {}
        if order is None:              # sm_120: the (2,512) group first, the smaller groups fill in behind it (~2 %)
            order = R2F_ORDER_ARCH.get(_cc(), "asc") if arch else "asc"
        self.order = order             # launch order of the groups: "asc" (Relaxer2's) or "desc" (largest islands first)
        self.default = default
        self.host = host
        self.defs = tuple(defs)        # extra -D options for every module (e.g. "-DPROF")
        self.prof = None               # set to a list to collect per-launch timings
        self._pin = {}

    def group_cfg(self, spt, bd):
        opts, ctas, minb = self.cfg.get((spt, bd), self.default)
        return tuple(sorted(opts)), ctas, minb

    def _fn(self, spt, opts=(), minb=1):
        key = (cp.cuda.Device().id, "relax2f", spt, tuple(opts), minb, self.defs)
        if key not in _mods:
            o = ["--std=c++17", "--use_fast_math", f"-DSPT={spt}", "-DLB_T=512", f"-DLB_B={minb}"]
            o += [f"-DF_{x}" for x in opts] + list(self.defs)
            if os.environ.get("SQ_LINEINFO"):
                o.append("-lineinfo")
            _mods[key] = cp.RawModule(code=_R2FSRC, options=tuple(o), name_expressions=["relax2f"])
        return _mods[key].get_function("relax2f")

    def launch_cfg(self, nmax, spt, bd, opts, ctas):
        """(dynamic smem bytes, CTAs per SM used to size the persistent grid)"""
        need = 16 * nmax + (2 * MAXNB * nmax if "SMEMNBR" in opts else 0)
        need = (need + 15) // 16 * 16
        per_sm = ctas or max(1, min(16, 2048 // bd))
        if "SHIST" not in opts:
            return need, per_sm
        smem = min(self.SMEM_SM // per_sm - self.SMEM_RESERVED - self.SMEM_STATIC, self.SMEM_BLOCK_MAX - self.SMEM_STATIC)
        full = need + 4 * 6 * MHIST * nmax          # the whole history of the largest island
        return max(need, min(smem // 16 * 16, (full + 15) // 16 * 16)), per_sm

    def _pinned(self, name, nbytes):
        """persistent page-locked staging buffer (grown by 25 % when too small)"""
        buf, size = self._pin.get(name, (None, 0))
        if size < nbytes:
            size = max(nbytes, 1 << 20) * 5 // 4
            buf = cp.cuda.alloc_pinned_memory(size)
            self._pin[name] = (buf, size)
        return buf

    def _pack(self, islands):
        B = len(islands)
        ns = np.fromiter((len(p) for p, _, _ in islands), np.int64, B)
        offs = np.zeros(B, np.int64)
        np.cumsum(ns[:-1], out=offs[1:])
        sumn = int(ns.sum())
        W = np.fromiter((w for _, w, _ in islands), np.float64, B)
        H = np.fromiter((h for _, _, h in islands), np.float64, B)
        wh = np.stack([W, H], 1).astype(np.float32)
        if self.host == "gpu" and all(p.dtype == np.float64 and p.flags.c_contiguous for p, _, _ in islands):
            # same values as Relaxer2: float64 x - 0.5 W (IEEE, GPU = CPU) rounded once to float32; angle just rounded
            P = np.frombuffer(self._pinned("in", 24 * sumn), np.float64, 3 * sumn).reshape(-1, 3)
            np.concatenate([p for p, _, _ in islands], out=P)
            dP = cp.asarray(P)
            k = cp.searchsorted(cp.asarray(offs), cp.arange(sumn), side="right") - 1
            dQ = cp.empty((sumn, 3), cp.float32)
            dQ[:, 0] = (dP[:, 0] - cp.asarray(0.5 * W)[k]).astype(cp.float32)
            dQ[:, 1] = (dP[:, 1] - cp.asarray(0.5 * H)[k]).astype(cp.float32)
            dQ[:, 2] = dP[:, 2].astype(cp.float32)
            return ns, offs, dQ.ravel(), wh, k
        Q = np.empty((sumn, 3), np.float32)
        for i, (p, w, h) in enumerate(islands):
            o = offs[i]
            Q[o:o + ns[i], 0] = p[:, 0] - 0.5 * w
            Q[o:o + ns[i], 1] = p[:, 1] - 0.5 * h
            Q[o:o + ns[i], 2] = p[:, 2]
        return ns, offs, cp.asarray(Q.ravel()), wh, None

    def _unpack(self, islands, dQ, o, ns, offs, k):
        sumn = int(ns.sum())
        if k is not None:
            # Relaxer2: float32 -> float64 (exact), then + 0.5 W / 0.5 H in float64; angle column only converted
            W = np.fromiter((w for _, w, _ in islands), np.float64, len(islands))
            H = np.fromiter((h for _, _, h in islands), np.float64, len(islands))
            Q3 = dQ.reshape(-1, 3)
            dP = cp.empty((sumn, 3), cp.float64)
            dP[:, 0] = Q3[:, 0].astype(cp.float64) + cp.asarray(0.5 * W)[k]
            dP[:, 1] = Q3[:, 1].astype(cp.float64) + cp.asarray(0.5 * H)[k]
            dP[:, 2] = Q3[:, 2].astype(cp.float64)
            P = np.frombuffer(self._pinned("out", 24 * sumn), np.float64, 3 * sumn).reshape(-1, 3)
            dP.get(out=P)
            Ps = [P[a:a + n].copy() for a, n in zip(offs.tolist(), ns.tolist())]
        else:
            Qo = cp.asnumpy(dQ).astype(np.float64).reshape(-1, 3)
            Ps = []
            for i, (p, W, H) in enumerate(islands):
                Pi = Qo[offs[i]:offs[i] + ns[i]].copy()
                Pi[:, 0] += 0.5 * W
                Pi[:, 1] += 0.5 * H
                Ps.append(Pi)
        it, st = o[:, 2].astype(np.int64).tolist(), o[:, 3].astype(np.int64).tolist()
        return [(Ps[i], o[i, 0], o[i, 1], it[i], st[i]) for i in range(len(islands))]

    def _stacked_launch(self, dQ, meta, dwh, og, B, n, steps, tol, wallw, stall_window):
        """run()'s launch for one group of B islands of n squares (relax2f.cu, this object's group configuration)"""
        spt, bd = _spt(n), _bd2(n, self.coarse)
        opts, ctas, minb = self.group_cfg(spt, bd)
        smem, per_sm = self.launch_cfg(n, spt, bd, opts, ctas)
        fn = self._fn(spt, opts, minb)
        if smem > 40 * 1024:
            fn.max_dynamic_shared_size_bytes = max(smem, fn.max_dynamic_shared_size_bytes)
        hist = cp.empty(6 * MHIST * B * n, cp.float32)
        nbr = cp.empty(1 if "SMEMNBR" in opts else MAXNB * B * n, cp.uint16)
        cnt = cp.zeros(1, cp.int32)
        fn((int(min(B, self.nsm * per_sm)),), (int(bd),),
           (dQ, meta, dwh, hist, nbr, og, cnt, np.int32(B), np.int32(steps), np.float32(tol), np.float32(wallw),
            np.int32(stall_window), np.int32(smem // 4), self._ecut_arr(B)), shared_mem=smem)

    def run(self, islands, steps=2000, tol=1e-5, wallw=4.0, stall_window=200):
        if not islands:
            return []
        B = len(islands)
        ns, offs, dQ, wh, krow = self._pack(islands)
        sumn = int(ns.sum())
        hist = cp.empty(6 * MHIST * sumn, cp.float32)
        bds = np.array([_bd2(n, self.coarse) for n in ns])
        spts = np.array([_spt(n) for n in ns])
        keys = sorted(set(zip(spts.tolist(), bds.tolist())), reverse=self.order == "desc")
        smemnbr = all("SMEMNBR" in self.group_cfg(*kk)[0] for kk in keys)
        nbr = cp.empty(1 if smemnbr else MAXNB * sumn, cp.uint16)
        keep = []
        for key in keys:
            sel = np.nonzero((spts == key[0]) & (bds == key[1]))[0]
            sel = sel[np.argsort(-ns[sel], kind="stable")]          # largest first
            meta = cp.asarray(np.stack([ns[sel], offs[sel]], 1).astype(np.int32).ravel())
            keep.append((sel, cp.zeros(4 * len(sel), cp.float32), meta, cp.asarray(wh[sel].ravel()),
                         cp.zeros(1, cp.int32), key))
        cp.cuda.Device().synchronize()     # inputs (default stream) complete before the non-blocking streams start
        if self.prof is not None:
            import time as _t
            ev0 = cp.cuda.Event()
            ev0.record(cp.cuda.Stream.null)
            ev0.synchronize()
            th = _t.perf_counter()
        streams, evs = [], []
        for sel, og, meta, dwh, cnt, key in keep:
            opts, ctas, minb = self.group_cfg(*key)
            smem, per_sm = self.launch_cfg(int(ns[sel].max()), key[0], key[1], opts, ctas)
            grid = int(min(len(sel), self.nsm * per_sm))
            fn = self._fn(key[0], opts, minb)
            if smem > 40 * 1024:      # dynamic + static above the 48 KB default needs the opt-in attribute
                fn.max_dynamic_shared_size_bytes = max(smem, fn.max_dynamic_shared_size_bytes)
            st = cp.cuda.Stream(non_blocking=True)
            with st:
                if self.prof is not None:
                    e1, e2 = cp.cuda.Event(), cp.cuda.Event()
                    e1.record(st)
                fn((grid,), (int(key[1]),), (dQ, meta, dwh, hist, nbr, og, cnt, np.int32(len(sel)), np.int32(steps),
                                             np.float32(tol), np.float32(wallw), np.int32(stall_window),
                                             np.int32(smem // 4), cp.zeros(len(sel), cp.float32)), shared_mem=smem)
                if self.prof is not None:
                    e2.record(st)
                    evs.append((e1, e2, key, sel, grid, smem, fn))
            streams.append(st)
        for st in streams:
            st.synchronize()
        o = np.zeros((B, 4))
        for sel, og, *_ in keep:
            o[sel] = cp.asnumpy(og).reshape(-1, 4)
        if self.prof is not None:
            self.prof.append(dict(kernels_wall=_t.perf_counter() - th, groups=[
                dict(spt=kk[0], bd=kk[1], isl=len(sl), nmin=int(ns[sl].min()), nmax=int(ns[sl].max()), grid=gr,
                     regs=f.num_regs, start=cp.cuda.get_elapsed_time(ev0, a), end=cp.cuda.get_elapsed_time(ev0, b),
                     iters=int(o[sl, 2].sum()),
                     occ=cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(f.kernel.ptr, kk[1], sm))
                for a, b, kk, sl, gr, sm, f in evs]))
        return self._unpack(islands, dQ, o, ns, offs, krow)


# ----------------------------------------------------------------------------- relax64f (result-identical FP64 quench)
_R64FSRC = open(os.path.join(os.path.dirname(__file__), "relax64f.cu")).read()


class Relaxer64Fast(Relaxer):
    """Drop-in for Relaxer("double") with bit-identical results (relax64f.cu with DEFAULT_DEFS: cos/sin once per
    evaluation into a global scratch array instead of a double sincos per neighbour pair; sign() without the
    int -> double conversion).  defs: relax64f.cu switches; ("-DNO_SEL", "-DCS_GLOBAL", "-DSGNSEL", "-DPF64") is
    faster still but NOT bit-identical (FP64 round-off level differences, see the kernel report)."""

    DEFAULT_DEFS = ("-DNO_SEL", "-DCS_GLOBAL", "-DSGNSEL")    # see relax64f.cu; each switch checked bit-identical
    # per compute capability (defs=None; SQ_ARCH_CFG=0 -> DEFAULT_DEFS everywhere).  sm_120 (RTX 5090): v in
    # registers + pipelined history loads (VREG VPF), 2-barrier single-value block sums (BSUM1 BRED2), FP64 compares /
    # max / sign products and exact 0.5 / 2 scalings on the integer pipes, SAT axis by selects (ICMP IEXP ISEL).  FP64
    # confirm x1.17-1.38 over DEFAULT_DEFS, x1.64-1.72 over Relaxer("double"); bit-identical on b_plain / b_soft / b_ok /
    # b_ok32 test batches.  VREG needs 3 n <= 12 * 256 (n <= 1024; run() falls back to a build without it).
    DEFS_ARCH = {(12, 0): DEFAULT_DEFS + ("-DICMP", "-DISEL", "-DIEXP", "-DBRED2", "-DBSUM1", "-DVREG", "-DVPF")}

    def __init__(self, real="double", defs=None):
        if defs is None:
            defs = self.DEFS_ARCH.get(_cc(), self.DEFAULT_DEFS) if _arch_tables() and real == "double" else self.DEFAULT_DEFS
        self.defs = tuple(defs)
        self.real = real
        self.dt = np.float32 if real == "float" else np.float64
        key = (cp.cuda.Device().id, "relax64f", real, tuple(defs))
        if key not in _mods:
            opts = ["--std=c++17", f"-DREAL={real}"] + (["--use_fast_math"] if real == "float" else []) + list(defs)
            if os.environ.get("SQ_LINEINFO"):
                opts.append("-lineinfo")
            _mods[key] = cp.RawModule(code=_R64FSRC, options=tuple(opts), name_expressions=["relax", "energy"])
        self.mod = _mods[key]
        self.f_relax = self.mod.get_function("relax")
        self.f_energy = self.mod.get_function("energy")

    def run(self, islands, steps=2000, tol=1e-5, wallw=4.0, stall_window=200, stream=None, concurrent=True):
        if not islands:
            return []
        if "-DVREG" in self.defs and 3 * max(len(p) for p, _, _ in islands) > 12 * 256:   # VR * max blockDim
            if getattr(self, "_novreg", None) is None:
                self._novreg = Relaxer64Fast(self.real, tuple(x for x in self.defs if x not in ("-DVREG", "-DVPF")))
            return self._novreg.run(islands, steps, tol, wallw, stall_window, stream, concurrent)
        ns, offs, sumn, Q, wh = self._pack(islands)
        B = len(islands)
        dt = self.dt
        isz = np.dtype(dt).itemsize
        dQ = cp.asarray(Q.astype(dt).ravel())
        work = cp.empty(15 * sumn, dt)
        hist = cp.empty(6 * MHIST * sumn, dt)
        nbr = cp.empty(MAXNB * sumn, cp.int32)
        nnb = cp.empty(sumn, cp.int32)
        ref = cp.empty(2 * sumn, dt)
        out = cp.zeros(4 * B, dt)
        cs_global = "-DCS_GLOBAL" in self.defs
        cs = cp.empty(2 * sumn if cs_global else 1, dt)
        thr = np.array([_threads(n) for n in ns])
        groups = []
        for t in np.unique(thr):
            sel = np.nonzero(thr == t)[0]
            meta = np.stack([ns[sel], offs[sel]], 1).astype(np.int32).ravel()
            smem = (66 + (0 if cs_global else 2 * int(ns[sel].max()))) * isz
            if "-DF32PRE" in self.defs:          # float x, y copies (relax64f.cu F32PRE)
                smem += 8 * int(ns[sel].max())
            groups.append((int(t), sel, cp.asarray(meta), cp.asarray(wh[sel].astype(dt).ravel()),
                           cp.zeros(4 * len(sel), dt), smem))
        if concurrent:
            cp.cuda.Device().synchronize()
        streams = []
        for t, sel, dmeta, dwh_g, out_g, smem in groups:
            if smem > 40 * 1024:
                self.f_relax.max_dynamic_shared_size_bytes = max(smem, self.f_relax.max_dynamic_shared_size_bytes)
            st = cp.cuda.Stream(non_blocking=True) if concurrent else cp.cuda.get_current_stream()
            with st:
                self.f_relax((len(sel),), (t,),
                             (dQ, dmeta, dwh_g, work, hist, nbr, nnb, ref, out_g, np.int32(steps),
                              dt(tol), dt(wallw), np.int32(stall_window), cs), shared_mem=smem)
            streams.append(st)
        for st in streams:
            st.synchronize()
        for t, sel, dmeta, dwh_g, out_g, smem in groups:
            out.reshape(B, 4)[cp.asarray(sel)] = out_g.reshape(-1, 4)
        Qo = cp.asnumpy(dQ).astype(np.float64).reshape(-1, 3)
        o = cp.asnumpy(out).astype(np.float64).reshape(B, 4)
        res = []
        for k, (p, W, H) in enumerate(islands):
            P = Qo[offs[k]:offs[k] + ns[k]].copy()
            P[:, 0] += 0.5 * W
            P[:, 1] += 0.5 * H
            res.append((P, o[k, 0], o[k, 1], int(o[k, 2]), int(o[k, 3])))
        return res

    def energy(self, islands, wallw=4.0):
        ns, offs, sumn, Q, wh = self._pack(islands)
        B = len(islands)
        dt = self.dt
        dQ = cp.asarray(Q.astype(dt).ravel())
        G = cp.zeros(3 * sumn, dt)
        nbr = cp.empty(MAXNB * sumn, cp.int32)
        nnb = cp.empty(sumn, cp.int32)
        ref = cp.empty(2 * sumn, dt)
        out = cp.zeros(2 * B, dt)
        meta = cp.asarray(np.stack([ns, offs], 1).astype(np.int32).ravel())
        smem = (66 + 2 * int(ns.max())) * np.dtype(dt).itemsize + (8 * int(ns.max()) if "-DF32PRE" in self.defs else 0)
        if smem > 40 * 1024:
            self.f_energy.max_dynamic_shared_size_bytes = max(smem, self.f_energy.max_dynamic_shared_size_bytes)
        self.f_energy((B,), (int(_threads(ns.max())),),
                      (dQ, meta, cp.asarray(wh.astype(dt).ravel()), G, nbr, nnb, ref, out, dt(wallw)), shared_mem=smem)
        Gn = cp.asnumpy(G).astype(np.float64).reshape(-1, 3)
        o = cp.asnumpy(out).astype(np.float64).reshape(B, 2)
        return o, [Gn[offs[k]:offs[k] + ns[k]] for k in range(B)]