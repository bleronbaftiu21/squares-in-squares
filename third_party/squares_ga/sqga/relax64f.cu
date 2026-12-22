// relax64f: relax.cu (the REAL=double final quench) with result-identical speedups for the 1/64-rate FP64 units of
// consumer GPUs.  Same thread->square mapping, same per-thread order of operations, same reductions.
//   * cos/sin of every square computed once per objective evaluation into shared memory (relax.cu calls sincos for
//     the own square AND again for every neighbour in range: ~7 extra double sincos per square per evaluation)
//   * SAT axis selection with selects instead of dynamically indexed local arrays (no local-memory traffic)
// Shared memory: 66 REALs (reductions) + 2 n REALs (cos, sin).
// RTX 5090 (sm_120) switches, each leaving every rounding FP64 operation unchanged (bit-identical on
// test batches; sm_120 default = sq.gpu.Relaxer64Fast.DEFS_ARCH):
//   BRED2: block_reduce2 without its trailing barrier.  BSUM1: block_sum as a single-value reduction (2 barriers).
//   VPF (with VREG): pipelined history-row loads in the register-resident two-loop, no per-pass barrier.
//   ICMP: compares / max / products with sgnr() on the integer pipes (bit patterns); ISEL: SAT axis vectors by selects
//   (no dynamically indexed local array); IEXP: exact 0.5 / 2 scalings as exponent arithmetic.
//   F32PRE: float pre-filter of the neighbour distance test - exact but measured 2-3 % SLOWER on the 5090 (off).
// ---- original header (relax.cu):
// Batched L-BFGS relaxation of unit squares in W x H rectangles.  One CTA per island.
// Compiled twice: REAL=float (search) and REAL=double (final quench).
//
// Energy  E = sum_pairs p^2 + WALLW * sum_walls v^2
//   p = rad(dtheta) - max_k |d . u_k|   (exact SAT penetration of two unit squares, >0 = overlap)
//   v = wall violation, half extent h = 0.5(|cos t|+|sin t|)
// Coordinates are island-centred: the container is [-W/2, W/2] x [-H/2, H/2].
// Mixed island sizes in one launch through per-island offsets.  Verlet neighbour lists
// (cutoff sqrt2 + SKIN) rebuilt in-kernel when any square moved > REBUILD since the last build.

#ifndef REAL
#define REAL float
#endif
#define MAXNB 28
#define MHIST 8
#define SKIN ((REAL)0.5)
#define REBUILD ((REAL)0.1)
#define STEPCAP ((REAL)0.1)
#ifndef VR
#define VR 12        // VREG: register elements per thread; needs 3 n <= VR * blockDim (n <= 1024 at 256 threads)
#endif

#ifdef PROF
__device__ unsigned long long PROFC[8];   // 0 objective (line search), 1 two-loop, 2 other, 3 rebuild+re-eval, 6 iters
#define PT(v) long long v = clock64()
#define PADD(k, v0) do { if (threadIdx.x == 0) atomicAdd(&PROFC[k], (unsigned long long)(clock64() - (v0))); } while (0)
#define PCNT(k) do { if (threadIdx.x == 0) atomicAdd(&PROFC[k], 1ull); } while (0)
#else
#define PT(v)
#define PADD(k, v0)
#define PCNT(k)
#endif

#ifdef SGNSEL
// same values as relax.cu's (x > 0) - (x < 0) converted to REAL (NaN -> 0), without the int -> double conversion
__device__ __forceinline__ REAL sgnr(REAL x) { return x > (REAL)0 ? (REAL)1 : (x < (REAL)0 ? (REAL)-1 : (REAL)0); }
#else
__device__ __forceinline__ REAL sgnr(REAL x) { return (REAL)((x > (REAL)0) - (x < (REAL)0)); }
#endif

#ifdef ICMP
// ICMP (REAL=double, with NO_SEL): the objective's FP64 comparisons, max() and multiplications by sgnr() (all exact
// operations) done on the integer pipes with the IEEE bit patterns instead of the 1/64-rate FP64 pipe (DSETP / DMNMX /
// DMUL).  Values identical for finite, non-NaN operands; every rounding FP64 operation (and its FMA contraction) unchanged.
#if !defined(NO_SEL)
#error "ICMP needs NO_SEL (it rewrites the array-indexed SAT branch)"
#endif
#define I64S ((long long)0x8000000000000000ULL)
__device__ __forceinline__ long long dbits(double x) { return __double_as_longlong(x); }
// x * sgnr(y): y == +-0 -> copysign(0, x) (x * +0), y < 0 -> -x, y > 0 -> x
__device__ __forceinline__ double msg(double x, double y) {
  const long long xb = dbits(x), yb = dbits(y);
  return __longlong_as_double((yb & ~I64S) == 0 ? (xb & I64S) : (xb ^ (yb & I64S)));
}
__device__ __forceinline__ bool agt(double w, double z) { return (dbits(w) & ~I64S) > (dbits(z) & ~I64S); }  // |w| > |z|
__device__ __forceinline__ bool le0(double p) { return dbits(p) <= 0; }        // p <= 0  (-0 -> INT64_MIN)
__device__ __forceinline__ bool gt0(double v) { return dbits(v) > 0; }         // v > 0
__device__ __forceinline__ bool gtnn(double r, double c) { return dbits(r) > dbits(c); }   // r > c, r and c >= +0
__device__ __forceinline__ double mxn(double m, double p) { return dbits(p) > dbits(m) ? p : m; }  // max, both >= +0
#ifdef IEXP
// IEXP: the objective's exact scalings by 0.5 / 2 as exponent-field integer arithmetic.  hlf(x) == 0.5 * x for x = +-0 or
// |x| >= 2^-1021 (every argument here: sums / differences of O(1) doubles, zero or >= 2^-106 in magnitude); dbl(x) == 2 * x
// for normal |x| < 2^1023 (penetrations p in (2^-60, 1.3)).  Not valid for subnormal / inf / NaN arguments.
__device__ __forceinline__ double hlf(double x) {
  const long long b = dbits(x);
  return (b & 0x7ff0000000000000LL) == 0 ? x : __longlong_as_double(b - (1LL << 52));
}
__device__ __forceinline__ double dbl(double x) { return __longlong_as_double(dbits(x) + (1LL << 52)); }
#define HALF(x) hlf(x)
#define TWICE(x) dbl(x)
#else
#define HALF(x) ((REAL)0.5 * (x))
#define TWICE(x) (2 * (x))
#endif
#endif

__device__ __forceinline__ REAL warp_sum(REAL v) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  return v;
}
__device__ __forceinline__ REAL warp_max(REAL v) {
  for (int o = 16; o; o >>= 1) v = max(v, __shfl_xor_sync(0xffffffff, v, o));
  return v;
}

// Two simultaneous block reductions (sum a, op b) with 2 barriers.
// sh must hold 2*32 + 2 REALs.  op: 0 = sum, 1 = max.
template <int OPB>
__device__ __forceinline__ void block_reduce2(REAL &a, REAL &b, REAL *sh) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
  a = warp_sum(a);
  b = OPB ? warp_max(b) : warp_sum(b);
  if (lane == 0) { sh[w] = a; sh[32 + w] = b; }
  __syncthreads();
  if (w == 0) {
    REAL x = lane < nw ? sh[lane] : (REAL)0;
    REAL y = lane < nw ? sh[32 + lane] : (OPB ? (REAL)-1e30 : (REAL)0);
    x = warp_sum(x);
    y = OPB ? warp_max(y) : warp_sum(y);
    if (lane == 0) { sh[64] = x; sh[65] = y; }
  }
  __syncthreads();
  a = sh[64]; b = sh[65];
#ifndef BRED2
  __syncthreads();
#endif
}

#ifdef BSUM1
// one value, 2 barriers: the same warp_sum tree for a as block_reduce2 (identical bits) without the dummy second
// reduction (5 extra DADD per warp + warp 0's second tree) and without the trailing barrier (slots 0..nw-1 / 64 are only
// rewritten after the next reduction's first barrier, i.e. after every thread has read sh[64])
__device__ __forceinline__ REAL block_sum(REAL a, REAL *sh) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
  a = warp_sum(a);
  if (lane == 0) sh[w] = a;
  __syncthreads();
  if (w == 0) {
    REAL x = lane < nw ? sh[lane] : (REAL)0;
    x = warp_sum(x);
    if (lane == 0) sh[64] = x;
  }
  __syncthreads();
  return sh[64];
}
#else
__device__ __forceinline__ REAL block_sum(REAL a, REAL *sh) {
  REAL b = 0;
  block_reduce2<0>(a, b, sh);
  return a;
}
#endif

struct Isl {
  int n;
  REAL hw, hh;  // half width / height
};

__device__ void build_nbr(const REAL *q, int n, int *nbr, int *nnb, REAL *ref) {
  const REAL c2 = ((REAL)1.41421356237 + SKIN) * ((REAL)1.41421356237 + SKIN);
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    REAL xi = q[3 * i], yi = q[3 * i + 1];
    int c = 0;
    for (int j = 0; j < n; j++) {
      if (j == i) continue;
      REAL dx = q[3 * j] - xi, dy = q[3 * j + 1] - yi;
      if (dx * dx + dy * dy <= c2) {
        if (c < MAXNB) nbr[i * MAXNB + c] = j;
        c++;
      }
    }
    nnb[i] = min(c, MAXNB);
    ref[2 * i] = xi;
    ref[2 * i + 1] = yi;
  }
  __syncthreads();
}

// energy + gradient; returns (E, maxpen) via block reduction.  sc/ss: smem scratch for cos/sin of all squares.
__device__ void objective(const REAL *q, REAL *g, const Isl &I, const int *nbr, const int *nnb,
                          REAL wallw, REAL *sh, REAL *sc, REAL *ss, REAL &E, REAL &mp) {
#ifdef F32PRE
  // F32PRE (with ICMP): float copies of the positions (dynamic smem after the 66 reduction REALs, or after cos/sin when
  // those live in smem) pre-filter the neighbour distance test: |float d2 - double d2| < 4e-5 near d2 = 2 while every |coordinate|
  // <= 64 (block flag `small`, else the plain double test), so d2f > 2.0011 / < 1.9991 decide the double test exactly.
#if !defined(ICMP) || defined(NO_PRESC)
#error "F32PRE needs ICMP and the cos/sin pre-pass"
#endif
  float *xf = reinterpret_cast<float *>(sc == sh + 66 ? ss + I.n : sh + 66), *yf = xf + I.n;
  int big = 0;
  for (int i = threadIdx.x; i < I.n; i += blockDim.x) {
    REAL s, c;
    sincos(q[3 * i + 2], &s, &c);
    sc[i] = c;
    ss[i] = s;
    const float a = (float)q[3 * i], b = (float)q[3 * i + 1];
    xf[i] = a; yf[i] = b;
    big |= !(fabsf(a) <= 64.f && fabsf(b) <= 64.f);
  }
  const bool small = !__syncthreads_or(big);
#elif !defined(NO_PRESC)
  for (int i = threadIdx.x; i < I.n; i += blockDim.x) {
    REAL s, c;
    sincos(q[3 * i + 2], &s, &c);
    sc[i] = c;
    ss[i] = s;
  }
  __syncthreads();
#endif
  REAL e = 0, m = 0;
  for (int i = threadIdx.x; i < I.n; i += blockDim.x) {
    const REAL x = q[3 * i], y = q[3 * i + 1];
#ifndef NO_PRESC
    const REAL s = ss[i], c = sc[i];
#else
    REAL s, c;
    sincos(q[3 * i + 2], &s, &c);
#endif
    REAL gx = 0, gy = 0, ga = 0;
#ifdef ICMP
    const REAL h = HALF(fabs(c) + fabs(s));
    const REAL dh = HALF(msg(-s, c) + msg(c, s));
    REAL v;
    v = h - x - I.hw; if (gt0(v)) { e += wallw * v * v; m = mxn(m, v); gx -= 2 * wallw * v; ga += 2 * wallw * v * dh; }
    v = x + h - I.hw; if (gt0(v)) { e += wallw * v * v; m = mxn(m, v); gx += 2 * wallw * v; ga += 2 * wallw * v * dh; }
    v = h - y - I.hh; if (gt0(v)) { e += wallw * v * v; m = mxn(m, v); gy -= 2 * wallw * v; ga += 2 * wallw * v * dh; }
    v = y + h - I.hh; if (gt0(v)) { e += wallw * v * v; m = mxn(m, v); gy += 2 * wallw * v; ga += 2 * wallw * v * dh; }
    const int cnt = nnb[i];
#ifdef F32PRE
    const float xfi = xf[i], yfi = yf[i];
#endif
    for (int k = 0; k < cnt; k++) {
      const int j = nbr[i * MAXNB + k];
#ifdef F32PRE
      const float dxf = xf[j] - xfi, dyf = yf[j] - yfi, d2f = dxf * dxf + dyf * dyf;
      if (small && d2f > 2.0011f) continue;
      const REAL dx = q[3 * j] - x, dy = q[3 * j + 1] - y;
      if (!(small && d2f < 1.9991f) && gtnn(dx * dx + dy * dy, (REAL)2.0000001)) continue;
#else
      const REAL dx = q[3 * j] - x, dy = q[3 * j + 1] - y;
      if (gtnn(dx * dx + dy * dy, (REAL)2.0000001)) continue;
#endif
#ifndef NO_PRESC
      const REAL sj = ss[j], cj = sc[j];
#else
      REAL sj, cj;
      sincos(q[3 * j + 2], &sj, &cj);
#endif
      const REAL cd = c * cj + s * sj, sd = c * sj - s * cj;
      const REAL rad = HALF((REAL)1 + fabs(cd) + fabs(sd));
      const REAL ux[4] = {c, -s, cj, -sj}, uy[4] = {s, c, sj, cj};
      int a = 0;
      REAL z = dx * ux[0] + dy * uy[0];
#pragma unroll
      for (int kk = 1; kk < 4; kk++) {
        REAL w = dx * ux[kk] + dy * uy[kk];
        if (agt(w, z)) { a = kk; z = w; }
      }
      const REAL p = rad - fabs(z);
      if (le0(p)) continue;
      e += HALF(p) * p;  // each pair visited twice
      m = mxn(m, p);
      const REAL rd = HALF(msg(-sd, cd) + msg(cd, sd));  // d rad / d(tj - ti)
      const REAL p2 = TWICE(p);
      const REAL ps = msg(p2, z);                               // 2 * p * sgnr(z)
#ifdef ISEL
      // ux[a] / uy[a] as selects of the same values (no dynamically indexed local array => no local-memory traffic)
      const REAL uxa = a == 0 ? c : a == 1 ? -s : a == 2 ? cj : -sj;
      const REAL uya = a == 0 ? s : a == 1 ? c : a == 2 ? sj : cj;
#else
      const REAL uxa = ux[a], uya = uy[a];
#endif
      gx += ps * uxa;
      gy += ps * uya;
      REAL dth = -rd;
      if (a < 2) dth -= msg(-dx * uya + dy * uxa, z);
      ga += p2 * dth;
    }
#else
    const REAL h = (REAL)0.5 * (fabs(c) + fabs(s));
    const REAL dh = (REAL)0.5 * (-s * sgnr(c) + c * sgnr(s));
    REAL v;
    v = h - x - I.hw; if (v > 0) { e += wallw * v * v; m = max(m, v); gx -= 2 * wallw * v; ga += 2 * wallw * v * dh; }
    v = x + h - I.hw; if (v > 0) { e += wallw * v * v; m = max(m, v); gx += 2 * wallw * v; ga += 2 * wallw * v * dh; }
    v = h - y - I.hh; if (v > 0) { e += wallw * v * v; m = max(m, v); gy -= 2 * wallw * v; ga += 2 * wallw * v * dh; }
    v = y + h - I.hh; if (v > 0) { e += wallw * v * v; m = max(m, v); gy += 2 * wallw * v; ga += 2 * wallw * v * dh; }
    const int cnt = nnb[i];
    for (int k = 0; k < cnt; k++) {
      const int j = nbr[i * MAXNB + k];
      const REAL dx = q[3 * j] - x, dy = q[3 * j + 1] - y;
      if (dx * dx + dy * dy > (REAL)2.0000001) continue;
#ifndef NO_PRESC
      const REAL sj = ss[j], cj = sc[j];
#else
      REAL sj, cj;
      sincos(q[3 * j + 2], &sj, &cj);
#endif
      const REAL cd = c * cj + s * sj, sd = c * sj - s * cj;
      const REAL rad = (REAL)0.5 * ((REAL)1 + fabs(cd) + fabs(sd));
#ifndef NO_SEL
      // axes u_k = (c,s), (-s,c), (cj,sj), (-sj,cj); first strictly larger |d.u_k| wins (relax.cu order)
      int a = 0;
      REAL z = dx * c + dy * s;
      REAL w;
      w = dx * -s + dy * c;  if (fabs(w) > fabs(z)) { a = 1; z = w; }
      w = dx * cj + dy * sj; if (fabs(w) > fabs(z)) { a = 2; z = w; }
      w = dx * -sj + dy * cj; if (fabs(w) > fabs(z)) { a = 3; z = w; }
      const REAL p = rad - fabs(z);
      if (p <= 0) continue;
      e += (REAL)0.5 * p * p;  // each pair visited twice
      m = max(m, p);
      const REAL sg = sgnr(z);
      const REAL rd = (REAL)0.5 * (-sd * sgnr(cd) + cd * sgnr(sd));  // d rad / d(tj - ti)
      const REAL uxa = a == 0 ? c : a == 1 ? -s : a == 2 ? cj : -sj;
      const REAL uya = a == 0 ? s : a == 1 ? c : a == 2 ? sj : cj;
      gx += 2 * p * sg * uxa;
      gy += 2 * p * sg * uya;
      REAL dth = -rd;
      if (a < 2) dth -= sg * (-dx * uya + dy * uxa);
#else
      const REAL ux[4] = {c, -s, cj, -sj}, uy[4] = {s, c, sj, cj};
      int a = 0;
      REAL z = dx * ux[0] + dy * uy[0];
#pragma unroll
      for (int kk = 1; kk < 4; kk++) {
        REAL w = dx * ux[kk] + dy * uy[kk];
        if (fabs(w) > fabs(z)) { a = kk; z = w; }
      }
      const REAL p = rad - fabs(z);
      if (p <= 0) continue;
      e += (REAL)0.5 * p * p;  // each pair visited twice
      m = max(m, p);
      const REAL sg = sgnr(z);
      const REAL rd = (REAL)0.5 * (-sd * sgnr(cd) + cd * sgnr(sd));  // d rad / d(tj - ti)
      gx += 2 * p * sg * ux[a];
      gy += 2 * p * sg * uy[a];
      REAL dth = -rd;
      if (a < 2) dth -= sg * (-dx * uy[a] + dy * ux[a]);
#endif
      ga += 2 * p * dth;
    }
#endif  // ICMP
    g[3 * i] = gx;
    g[3 * i + 1] = gy;
    g[3 * i + 2] = ga;
  }
  block_reduce2<1>(e, m, sh);
  E = e;
  mp = m;
}

// Q: [sumn*3] in/out.  meta: per island {n, off}.  wh: per island {W, H}.
// work: [sumn*3*5], hist: [sumn*3*2*MHIST], nbr: [sumn*MAXNB], nnb: [sumn], ref: [sumn*2]
// out: per island {E, maxpen, iters, status}; status 1 = converged (maxpen<tol), 2 = stalled, 0 = steps
// cs: [2*sumn] cos/sin scratch (CS_GLOBAL; otherwise cos/sin live in dynamic smem after the 66 reduction REALs)
extern "C" __global__ void relax(REAL *__restrict__ Q, const int *__restrict__ meta, const REAL *__restrict__ wh,
                                 REAL *__restrict__ work, REAL *__restrict__ hist, int *__restrict__ nbrs,
                                 int *__restrict__ nnbs, REAL *__restrict__ refs, REAL *__restrict__ out, int steps,
                                 REAL tol, REAL wallw, int stall_window, REAL *__restrict__ cs) {
  extern __shared__ unsigned char smem_raw[];
  REAL *sh = reinterpret_cast<REAL *>(smem_raw);  // 66 REALs, then cos[n], sin[n]
  __shared__ REAL rho[MHIST], alph[MHIST];
  const int b = blockIdx.x, tid = threadIdx.x;
  Isl I;
  I.n = meta[2 * b];
  const int off = meta[2 * b + 1];
#ifdef CS_GLOBAL
  REAL *sc = cs + 2 * off, *ss = sc + I.n;
#else
  REAL *sc = sh + 66, *ss = sc + I.n;
#endif
  I.hw = (REAL)0.5 * wh[2 * b];
  I.hh = (REAL)0.5 * wh[2 * b + 1];
  const int d = 3 * I.n;
  REAL *q = Q + 3 * off;
  REAL *g = work + 15 * off, *dir = g + d, *qt = dir + d, *gt = qt + d, *v = gt + d;
  REAL *S = hist + 6 * MHIST * off, *Y = S + MHIST * d;
  int *nbr = nbrs + MAXNB * off, *nnb = nnbs + off;
  REAL *ref = refs + 2 * off;

  build_nbr(q, I.n, nbr, nnb, ref);
  REAL E, mp;
  objective(q, g, I, nbr, nnb, wallw, sh, sc, ss, E, mp);
  int stored = 0, last = 0, it = 0, status = 0;
  REAL gamma = (REAL)0.2;
  REAL Ewin = E;
  for (it = 0; it < steps; it++) {
    if (mp < tol) { status = 1; break; }
    PCNT(6);
    PT(t_two);
#if defined(VREG) && defined(VPF)
    // VREG + software pipeline (sm_120): the dot's history row of pass j+1 and the update's row of pass j are
    // loaded before pass j's block reduction (their L2 latency overlaps it); loop 2 starts with loop 1's last Y row.
    // No barrier at the end of a pass (v lives in registers; with BSUM1 / BRED2 the reduction slots are safe without).
    // Same element order, same operations, same operand order as VREG => same bits.
#if !defined(BSUM1) && !defined(BRED2)
#error "VPF drops the per-pass barrier: needs BSUM1 or BRED2"
#endif
    REAL vr[VR], hr[VR], nr[VR];
#pragma unroll
    for (int u = 0; u < VR; u++) { const int k = tid + u * blockDim.x; vr[u] = k < d ? g[k] : (REAL)0; }
    __syncthreads();
    if (stored > 0) {
      const int h0 = (last - 1 + MHIST) % MHIST;
#pragma unroll
      for (int u = 0; u < VR; u++) { const int k = tid + u * blockDim.x; hr[u] = k < d ? S[h0 * d + k] : (REAL)0; }
    }
    for (int j = 0; j < stored; j++) {
      const int hh = (last - 1 - j + MHIST) % MHIST;
      REAL z = 0;
#pragma unroll
      for (int u = 0; u < VR; u++) { const int k = tid + u * blockDim.x; if (k < d) z += hr[u] * vr[u]; }
#pragma unroll
      for (int u = 0; u < VR; u++) { const int k = tid + u * blockDim.x; nr[u] = k < d ? Y[hh * d + k] : (REAL)0; }
      if (j + 1 < stored) {
        const int hn = (last - 2 - j + 2 * MHIST) % MHIST;
#pragma unroll
        for (int u = 0; u < VR; u++) { const int k = tid + u * blockDim.x; hr[u] = k < d ? S[hn * d + k] : (REAL)0; }
      }
      z = block_sum(z, sh) * rho[hh];
      if (tid == 0) alph[hh] = z;
#pragma unroll
      for (int u = 0; u < VR; u++) { const int k = tid + u * blockDim.x; if (k < d) vr[u] -= z * nr[u]; }
    }
#pragma unroll
    for (int u = 0; u < VR; u++) { vr[u] *= gamma; hr[u] = nr[u]; }     // hr = Y row of age stored-1 (loop 2's first)
    __syncthreads();
    for (int j = stored - 1; j >= 0; j--) {
      const int hh = (last - 1 - j + MHIST) % MHIST;
      REAL z = 0;
#pragma unroll
      for (int u = 0; u < VR; u++) { const int k = tid + u * blockDim.x; if (k < d) z += hr[u] * vr[u]; }
#pragma unroll
      for (int u = 0; u < VR; u++) { const int k = tid + u * blockDim.x; nr[u] = k < d ? S[hh * d + k] : (REAL)0; }
      if (j > 0) {
        const int hn = (last - j + MHIST) % MHIST;
#pragma unroll
        for (int u = 0; u < VR; u++) { const int k = tid + u * blockDim.x; hr[u] = k < d ? Y[hn * d + k] : (REAL)0; }
      }
      z = block_sum(z, sh) * rho[hh];
      const REAL a = alph[hh] - z;
#pragma unroll
      for (int u = 0; u < VR; u++) { const int k = tid + u * blockDim.x; if (k < d) vr[u] += a * nr[u]; }
    }
    __syncthreads();
    PADD(1, t_two);
    PT(t_oth);
    REAL slope = 0, dmax = 0;
#pragma unroll
    for (int u = 0; u < VR; u++) {
      const int k = tid + u * blockDim.x;
      if (k < d) {
        dir[k] = -vr[u];
        slope += g[k] * dir[k];
        dmax = max(dmax, fabs(dir[k]));
      }
    }
#elif defined(VREG)
    // two-loop recursion with the own elements of v (k = tid + u*blockDim, u < VR) in registers instead of global
    // memory (v is only ever touched by its owning thread here); same element order, same operations
    REAL vr[VR];
#pragma unroll
    for (int u = 0; u < VR; u++) { const int k = tid + u * blockDim.x; vr[u] = k < d ? g[k] : (REAL)0; }
    __syncthreads();
    for (int j = 0; j < stored; j++) {
      const int hh = (last - 1 - j + MHIST) % MHIST;
      REAL z = 0;
#pragma unroll
      for (int u = 0; u < VR; u++) { const int k = tid + u * blockDim.x; if (k < d) z += S[hh * d + k] * vr[u]; }
      z = block_sum(z, sh) * rho[hh];
      if (tid == 0) alph[hh] = z;
#pragma unroll
      for (int u = 0; u < VR; u++) { const int k = tid + u * blockDim.x; if (k < d) vr[u] -= z * Y[hh * d + k]; }
      __syncthreads();
    }
#pragma unroll
    for (int u = 0; u < VR; u++) vr[u] *= gamma;
    __syncthreads();
    for (int j = stored - 1; j >= 0; j--) {
      const int hh = (last - 1 - j + MHIST) % MHIST;
      REAL z = 0;
#pragma unroll
      for (int u = 0; u < VR; u++) { const int k = tid + u * blockDim.x; if (k < d) z += Y[hh * d + k] * vr[u]; }
      z = block_sum(z, sh) * rho[hh];
      const REAL a = alph[hh] - z;
#pragma unroll
      for (int u = 0; u < VR; u++) { const int k = tid + u * blockDim.x; if (k < d) vr[u] += a * S[hh * d + k]; }
      __syncthreads();
    }
    PADD(1, t_two);
    PT(t_oth);
    REAL slope = 0, dmax = 0;
#pragma unroll
    for (int u = 0; u < VR; u++) {
      const int k = tid + u * blockDim.x;
      if (k < d) {
        dir[k] = -vr[u];
        slope += g[k] * dir[k];
        dmax = max(dmax, fabs(dir[k]));
      }
    }
#elif defined(PF64)
    // two-loop recursion: own elements of v loaded once per step (dot + update), the update's history row loaded
    // before the block reduction (its latency overlaps the reduction); v still lives in global memory
    for (int k = tid; k < d; k += blockDim.x) v[k] = g[k];
    __syncthreads();
    for (int j = 0; j < stored; j++) {
      const int hh = (last - 1 - j + MHIST) % MHIST;
      REAL z = 0, vr[VR], yr[VR];
#pragma unroll
      for (int u = 0; u < VR; u++) {
        const int k = tid + u * blockDim.x;
        if (k < d) { vr[u] = v[k]; z += S[hh * d + k] * vr[u]; yr[u] = Y[hh * d + k]; }
      }
      z = block_sum(z, sh) * rho[hh];
      if (tid == 0) alph[hh] = z;
#pragma unroll
      for (int u = 0; u < VR; u++) { const int k = tid + u * blockDim.x; if (k < d) v[k] = vr[u] - z * yr[u]; }
      __syncthreads();
    }
    for (int k = tid; k < d; k += blockDim.x) v[k] *= gamma;
    __syncthreads();
    for (int j = stored - 1; j >= 0; j--) {
      const int hh = (last - 1 - j + MHIST) % MHIST;
      REAL z = 0, vr[VR], sr[VR];
#pragma unroll
      for (int u = 0; u < VR; u++) {
        const int k = tid + u * blockDim.x;
        if (k < d) { vr[u] = v[k]; z += Y[hh * d + k] * vr[u]; sr[u] = S[hh * d + k]; }
      }
      z = block_sum(z, sh) * rho[hh];
      const REAL a = alph[hh] - z;
#pragma unroll
      for (int u = 0; u < VR; u++) { const int k = tid + u * blockDim.x; if (k < d) v[k] = vr[u] + a * sr[u]; }
      __syncthreads();
    }
    PADD(1, t_two);
    PT(t_oth);
    REAL slope = 0, dmax = 0;
    for (int k = tid; k < d; k += blockDim.x) {
      dir[k] = -v[k];
      slope += g[k] * dir[k];
      dmax = max(dmax, fabs(dir[k]));
    }
#else
    // two-loop recursion
    for (int k = tid; k < d; k += blockDim.x) v[k] = g[k];
    __syncthreads();
    for (int j = 0; j < stored; j++) {
      const int hh = (last - 1 - j + MHIST) % MHIST;
      REAL z = 0;
      for (int k = tid; k < d; k += blockDim.x) z += S[hh * d + k] * v[k];
      z = block_sum(z, sh) * rho[hh];
      if (tid == 0) alph[hh] = z;
      for (int k = tid; k < d; k += blockDim.x) v[k] -= z * Y[hh * d + k];
      __syncthreads();
    }
    for (int k = tid; k < d; k += blockDim.x) v[k] *= gamma;
    __syncthreads();
    for (int j = stored - 1; j >= 0; j--) {
      const int hh = (last - 1 - j + MHIST) % MHIST;
      REAL z = 0;
      for (int k = tid; k < d; k += blockDim.x) z += Y[hh * d + k] * v[k];
      z = block_sum(z, sh) * rho[hh];
      const REAL a = alph[hh] - z;
      for (int k = tid; k < d; k += blockDim.x) v[k] += a * S[hh * d + k];
      __syncthreads();
    }
    PADD(1, t_two);
    PT(t_oth);
    REAL slope = 0, dmax = 0;
    for (int k = tid; k < d; k += blockDim.x) {
      dir[k] = -v[k];
      slope += g[k] * dir[k];
      dmax = max(dmax, fabs(dir[k]));
    }
#endif
    block_reduce2<1>(slope, dmax, sh);
    if (!(slope < (REAL)-1e-30)) {  // not a descent direction: reset to steepest descent
      slope = 0; dmax = 0;
      for (int k = tid; k < d; k += blockDim.x) {
        dir[k] = -g[k];
        slope -= g[k] * g[k];
        dmax = max(dmax, fabs(g[k]));
      }
      block_reduce2<1>(slope, dmax, sh);
      stored = 0;
      if (!(slope < 0)) { status = 2; break; }
    }
    REAL step = min((REAL)1, STEPCAP / max((REAL)1e-30, dmax));
    REAL En = E, mpn = mp;
    bool ok = false;
    PADD(2, t_oth);
    PT(t_obj);
    for (int ls = 0; ls < 12; ls++) {   // 12 halvings: beyond that the island has stalled (see relax2 profile)
      for (int k = tid; k < d; k += blockDim.x) qt[k] = q[k] + step * dir[k];
      __syncthreads();
      objective(qt, gt, I, nbr, nnb, wallw, sh, sc, ss, En, mpn);
      if (En <= E + (REAL)1e-4 * step * slope) { ok = true; break; }
      step *= (REAL)0.5;
    }
    PADD(0, t_obj);
    if (!ok) { status = 2; break; }
    PT(t_oth2);
    // history update + displacement check
    REAL sy = 0, yy = 0, disp = 0;
    for (int k = tid; k < d; k += blockDim.x) {
      const REAL sk = qt[k] - q[k], yk = gt[k] - g[k];
      v[k] = sk; dir[k] = yk;
      sy += sk * yk; yy += yk * yk;
    }
    for (int i = tid; i < I.n; i += blockDim.x) {
      const REAL dx = qt[3 * i] - ref[2 * i], dy = qt[3 * i + 1] - ref[2 * i + 1];
      disp = max(disp, dx * dx + dy * dy);
    }
    block_reduce2<0>(sy, yy, sh);
    REAL dm2 = disp, dummy = 0;
    block_reduce2<1>(dummy, dm2, sh);
    if (sy > (REAL)1e-20 * max((REAL)1, yy) && yy > 0) {
      for (int k = tid; k < d; k += blockDim.x) { S[last * d + k] = v[k]; Y[last * d + k] = dir[k]; }
      if (tid == 0) rho[last] = (REAL)1 / sy;
      gamma = sy / yy;
      last = (last + 1) % MHIST;
      stored = min(MHIST, stored + 1);
    }
    for (int k = tid; k < d; k += blockDim.x) { q[k] = qt[k]; g[k] = gt[k]; }
    __syncthreads();
    E = En; mp = mpn;
    PADD(2, t_oth2);
    if (dm2 > REBUILD * REBUILD) {
      PT(t_rb);
      build_nbr(q, I.n, nbr, nnb, ref);
      objective(q, g, I, nbr, nnb, wallw, sh, sc, ss, E, mp);
      PADD(3, t_rb);
    }
    if (stall_window > 0 && (it + 1) % stall_window == 0) {
      // stalled: energy barely moving while still clearly infeasible
      if (E > (REAL)0.97 * Ewin && mp > (REAL)100 * tol) { status = 2; it++; break; }
      Ewin = E;
    }
  }
  if (tid == 0) {
    out[4 * b] = E;
    out[4 * b + 1] = mp;
    out[4 * b + 2] = (REAL)it;
    out[4 * b + 3] = (REAL)status;
  }
}

// energy/gradient only (for tests)
extern "C" __global__ void energy(const REAL *__restrict__ Q, const int *__restrict__ meta, const REAL *__restrict__ wh,
                                  REAL *__restrict__ G, int *__restrict__ nbrs, int *__restrict__ nnbs,
                                  REAL *__restrict__ refs, REAL *__restrict__ out, REAL wallw) {
  extern __shared__ unsigned char smem_raw[];
  REAL *sh = reinterpret_cast<REAL *>(smem_raw);
  const int b = blockIdx.x;
  Isl I;
  I.n = meta[2 * b];
  REAL *sc = sh + 66, *ss = sc + I.n;
  const int off = meta[2 * b + 1];
  I.hw = (REAL)0.5 * wh[2 * b];
  I.hh = (REAL)0.5 * wh[2 * b + 1];
  build_nbr(Q + 3 * off, I.n, nbrs + MAXNB * off, nnbs + off, refs + 2 * off);
  REAL E, mp;
  objective(Q + 3 * off, G + 3 * off, I, nbrs + MAXNB * off, nnbs + off, wallw, sh, sc, ss, E, mp);
  if (threadIdx.x == 0) { out[2 * b] = E; out[2 * b + 1] = mp; }
}