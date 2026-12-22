// relax2f: relax2.cu with result-identical speedups.  Same thread->square mapping, same per-thread operation order and
// the same reduction trees as relax2.cu => bit-identical E / maxpen / positions / iterations / status.
//
// Profile of relax2 on GA batches (RTX 3090): the large-island launches move 840-960 GB/s of
// L-BFGS history (each iteration streams the 2 x 8 x 3n history floats twice through the two-loop recursion and writes
// one entry: 408 bytes per square-iteration) - the kernel is DRAM-bandwidth bound; barrier/latency tweaks alone do not
// help.  Compile-time switches:
//   F_SHIST   : history in shared memory.  Per island K = how many entries fit into the smem budget (kernel argument
//               hbudget, floats of dynamic smem per CTA).  K >= 8: the whole history lives in smem with the same ring
//               layout (global history untouched).  Otherwise the newest K entries are read from a smem ring of K+1
//               slots (one spare slot absorbs the unconditional pre-curvature-check write) and every entry is still
//               written through to the global ring, from which the older entries are read.  Traffic per iteration
//               drops from 17 to (2 * (stored - K) + 1) entry passes.
//   F_RED1    : one-barrier block reductions: every warp redoes the second-level xor tree (identical bits in every lane,
//               float addition being commutative) from double-buffered partials, instead of warp 0 + barrier + slot.
//   F_SMEMNBR : neighbour lists in shared memory instead of global (smem 56 n bytes per CTA; competes with F_SHIST).
//   LB_T/LB_B : __launch_bounds__(LB_T, LB_B).
//   F_PREFETCH: two-loop software pipeline - entry jj+1 is loaded into registers while the reduction of entry jj runs
//               (pays off where the history comes from L2/DRAM, i.e. the large islands); loop 2 reuses loop 1's last entry.
// Also available (no gain on the RTX 3090): F_FASTRED (single-value bsum, no trailing barrier).
// Float history only.  The energy / gradient / line search / stopping rules are relax2.cu's.

#ifndef SPT
#define SPT 1
#endif
#define MAXNB 28
#define MHIST 8
#define SKIN 0.5f
#define REBUILD2 0.01f      // (0.1)^2
#define STEPCAP 0.1f
#ifndef LS_MAX
#define LS_MAX 12
#endif
#ifndef LS_NOISE
#define LS_NOISE 0.f
#endif

#ifdef PROF
__device__ unsigned long long PROFC[16];   // 0 objective, 1 two-loop, 2 direction/slope, 3 accept, 4 rebuild, 5 evals, 6 iters, 7 island total
#define PT(v) long long v = clock64()
#define PADD(k, v0) do { if (threadIdx.x == 0) atomicAdd(&PROFC[k], (unsigned long long)(clock64() - (v0))); } while (0)
#define PCNT(k) do { if (threadIdx.x == 0) atomicAdd(&PROFC[k], 1ull); } while (0)
#else
#define PT(v)
#define PADD(k, v0)
#define PCNT(k)
#endif

__device__ __forceinline__ float sgnr(float x) { return (float)((x > 0.f) - (x < 0.f)); }
__device__ __forceinline__ float wsum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o); return v; }
__device__ __forceinline__ float wmax(float v) { for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o)); return v; }

#ifdef F_RED1
struct RedT { float *buf; int k; };     // 2 x 96 partial slots, alternating per call (a slot is rewritten two calls
#define RED_ARG RedT &                  // later, i.e. after the next call's barrier, when every warp has read it)
__device__ __forceinline__ void reduce3(float &a, float &b, float &c, RedT &R) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
  float *red = R.buf + (R.k & 1) * 96;
  R.k++;
  a = wsum(a); b = wsum(b); c = wmax(c);
  if (lane == 0) { red[w] = a; red[32 + w] = b; red[64 + w] = c; }
  __syncthreads();
  const float x = lane < nw ? red[lane] : 0.f, y = lane < nw ? red[32 + lane] : 0.f, z = lane < nw ? red[64 + lane] : -1e30f;
  a = wsum(x); b = wsum(y); c = wmax(z);
}
__device__ __forceinline__ float bsum(float a, RedT &R) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
  float *red = R.buf + (R.k & 1) * 96;
  R.k++;
  a = wsum(a);
  if (lane == 0) red[w] = a;
  __syncthreads();
  const float x = lane < nw ? red[lane] : 0.f;
  return wsum(x);
}
#else
#define RED_ARG float *
// three-way reduction (sum a, sum b, max c); red holds 3*32+3 floats (relax2.cu)
__device__ __forceinline__ void reduce3(float &a, float &b, float &c, float *red) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
  a = wsum(a); b = wsum(b); c = wmax(c);
  if (lane == 0) { red[w] = a; red[32 + w] = b; red[64 + w] = c; }
  __syncthreads();
  if (w == 0) {
    float x = lane < nw ? red[lane] : 0.f, y = lane < nw ? red[32 + lane] : 0.f, z = lane < nw ? red[64 + lane] : -1e30f;
    x = wsum(x); y = wsum(y); z = wmax(z);
    if (lane == 0) { red[96] = x; red[97] = y; red[98] = z; }
  }
  __syncthreads();
  a = red[96]; b = red[97]; c = red[98];
#ifndef F_FASTRED
  __syncthreads();
#endif
}
#ifdef F_FASTRED
__device__ __forceinline__ float bsum(float a, float *red) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
  a = wsum(a);
  if (lane == 0) red[w] = a;
  __syncthreads();
  if (w == 0) {
    float x = lane < nw ? red[lane] : 0.f;
    x = wsum(x);
    if (lane == 0) red[96] = x;
  }
  __syncthreads();
  return red[96];
}
#else
__device__ __forceinline__ float bsum(float a, float *red) { float b = 0.f, c = 0.f; reduce3(a, b, c, red); return a; }
#endif
#endif

struct Ctx {
  int n;
  float hw, hh;
  float *sx, *sy, *sc, *ss;          // smem: trial positions + cos/sin of all squares
  const unsigned short *nbr;         // [MAXNB][n]
};

// stage trial positions (q + step*d) of own squares into smem, then evaluate E, maxpen and own gradient gt
__device__ __forceinline__ void objective(const float (&q)[3 * SPT], const float (&d)[3 * SPT], float step,
                                          float (&gt)[3 * SPT], const int (&cnt)[SPT], const Ctx &C, float wallw,
                                          RED_ARG red, float &E, float &mp) {
  const int bd = blockDim.x;
#pragma unroll
  for (int j = 0; j < SPT; j++) {
    const int i = threadIdx.x + j * bd;
    if (i < C.n) {
      const float x = q[3 * j] + step * d[3 * j], y = q[3 * j + 1] + step * d[3 * j + 1], t = q[3 * j + 2] + step * d[3 * j + 2];
      float s, c;
      __sincosf(t, &s, &c);
      C.sx[i] = x; C.sy[i] = y; C.sc[i] = c; C.ss[i] = s;
    }
  }
  __syncthreads();
  float e = 0.f, m = 0.f;
#pragma unroll
  for (int j = 0; j < SPT; j++) {
    const int i = threadIdx.x + j * bd;
    float gx = 0.f, gy = 0.f, ga = 0.f;
    if (i < C.n) {
      const float x = C.sx[i], y = C.sy[i], c = C.sc[i], s = C.ss[i];
      const float h = 0.5f * (fabsf(c) + fabsf(s)), dh = 0.5f * (-s * sgnr(c) + c * sgnr(s));
      float v;
      v = h - x - C.hw; if (v > 0.f) { e += wallw * v * v; m = fmaxf(m, v); gx -= 2.f * wallw * v; ga += 2.f * wallw * v * dh; }
      v = x + h - C.hw; if (v > 0.f) { e += wallw * v * v; m = fmaxf(m, v); gx += 2.f * wallw * v; ga += 2.f * wallw * v * dh; }
      v = h - y - C.hh; if (v > 0.f) { e += wallw * v * v; m = fmaxf(m, v); gy -= 2.f * wallw * v; ga += 2.f * wallw * v * dh; }
      v = y + h - C.hh; if (v > 0.f) { e += wallw * v * v; m = fmaxf(m, v); gy += 2.f * wallw * v; ga += 2.f * wallw * v * dh; }
      for (int k = 0; k < cnt[j]; k++) {
        const int jj = C.nbr[k * C.n + i];
        const float dx = C.sx[jj] - x, dy = C.sy[jj] - y;
        if (dx * dx + dy * dy > 2.0000001f) continue;
        const float cj = C.sc[jj], sj = C.ss[jj];
        const float cd = c * cj + s * sj, sd = c * sj - s * cj;
        const float rad = 0.5f * (1.f + fabsf(cd) + fabsf(sd));
        float z0 = dx * c + dy * s, z1 = -dx * s + dy * c, z2 = dx * cj + dy * sj, z3 = -dx * sj + dy * cj;
        int a = 0; float z = z0;
        if (fabsf(z1) > fabsf(z)) { a = 1; z = z1; }
        if (fabsf(z2) > fabsf(z)) { a = 2; z = z2; }
        if (fabsf(z3) > fabsf(z)) { a = 3; z = z3; }
        const float p = rad - fabsf(z);
        if (p <= 0.f) continue;
        e += 0.5f * p * p;
        m = fmaxf(m, p);
        const float sg = sgnr(z);
        const float rd = 0.5f * (-sd * sgnr(cd) + cd * sgnr(sd));
        const float ux = a == 0 ? c : a == 1 ? -s : a == 2 ? cj : -sj;
        const float uy = a == 0 ? s : a == 1 ? c : a == 2 ? sj : cj;
        gx += 2.f * p * sg * ux;
        gy += 2.f * p * sg * uy;
        float dth = -rd;
        if (a < 2) dth -= sg * (-dx * uy + dy * ux);
        ga += 2.f * p * dth;
      }
    }
    gt[3 * j] = gx; gt[3 * j + 1] = gy; gt[3 * j + 2] = ga;
  }
  float dummy = 0.f;
  reduce3(e, dummy, m, red);
  E = e; mp = m;
}

// neighbour lists from the positions currently staged in smem
__device__ __forceinline__ void rebuild(const Ctx &C, unsigned short *nbr, int (&cnt)[SPT], float (&rx)[SPT], float (&ry)[SPT]) {
  const float c2 = (1.41421356f + SKIN) * (1.41421356f + SKIN);
#pragma unroll
  for (int j = 0; j < SPT; j++) {
    const int i = threadIdx.x + j * blockDim.x;
    cnt[j] = 0;
    if (i < C.n) {
      const float x = C.sx[i], y = C.sy[i];
      int c = 0;
      for (int jj = 0; jj < C.n; jj++) {
        const float dx = C.sx[jj] - x, dy = C.sy[jj] - y;
        if (jj != i && dx * dx + dy * dy <= c2) { if (c < MAXNB) nbr[c * C.n + i] = (unsigned short)jj; c++; }
      }
      cnt[j] = min(c, MAXNB);
      rx[j] = x; ry[j] = y;
    }
  }
  __syncthreads();
}

#ifdef LB_T
#define LBOUNDS __launch_bounds__(LB_T, LB_B)
#else
#define LBOUNDS
#endif

// relax2's arguments + hbudget: floats of dynamic smem per CTA (F_SHIST: history entries that fit beyond the positions
// and the optional smem neighbour lists live in smem).
extern "C" __global__ void LBOUNDS relax2f(float *__restrict__ Q, const int *__restrict__ meta, const float *__restrict__ wh,
                                           float *__restrict__ hist, unsigned short *__restrict__ nbrs,
                                           float *__restrict__ out, int *__restrict__ counter, int B, int steps,
                                           float tol, float wallw, int stall_window, int hbudget, const float *__restrict__ ecut) {
  extern __shared__ float smem[];
#ifdef F_RED1
  __shared__ float redbuf[192];
  RedT red{redbuf, 0};
#else
  __shared__ float red[100];
#endif
  __shared__ float rho[MHIST], alph[MHIST];
  __shared__ int s_b;
  const int tid = threadIdx.x, bd = blockDim.x;
  while (true) {
    if (tid == 0) s_b = atomicAdd(counter, 1);
    __syncthreads();
    const int b = s_b;
    __syncthreads();
    if (b >= B) break;
    PT(t_isl);
    Ctx C;
    C.n = meta[2 * b];
    const int off = meta[2 * b + 1];
    C.hw = 0.5f * wh[2 * b];
    C.hh = 0.5f * wh[2 * b + 1];
    const int n = C.n;
    C.sx = smem; C.sy = smem + n; C.sc = smem + 2 * n; C.ss = smem + 3 * n;
#ifdef F_SMEMNBR
    unsigned short *nbr = reinterpret_cast<unsigned short *>(smem + 4 * n);
    const int nbrf = (MAXNB / 2) * n;
#else
    unsigned short *nbr = nbrs + (size_t)MAXNB * off;
    const int nbrf = 0;
#endif
    C.nbr = nbr;
    float *S = hist + (size_t)6 * MHIST * off, *Y = S + (size_t)3 * MHIST * n;
#ifdef F_SHIST
    // smem ring: KS slots of [3][n] for S, then KS for Y.  full: KS = 8 slots indexed like the global ring.
    int KS = (hbudget - 4 * n - nbrf) / (6 * n);
    const bool full = KS >= MHIST;
    KS = full ? MHIST : max(KS, 1);
    const int K = full ? MHIST : KS - 1;          // live smem entries (the newest K)
    float *HS = smem + 4 * n + nbrf, *HY = HS + (size_t)3 * KS * n;
    int snext = 0;                                // smem slot of the next write (= accepted entries so far % KS)
#define SH_IN(a) (full || (a) < K)
#define SH_SLOT(a, hh) (full ? (hh) : (snext - 1 - (a) < 0 ? snext - 1 - (a) + KS : snext - 1 - (a)))
#else
#define SH_IN(a) false
#define SH_SLOT(a, hh) 0
    float *HS = S, *HY = Y;
#endif
// load own components of history entry age a (S and/or Y) into registers; smem copy when resident
#define LD_VEC(dst, src)                                                                                          \
    {                                                                                                             \
      _Pragma("unroll") for (int j = 0; j < SPT; j++) {                                                          \
        const int i = tid + j * bd;                                                                               \
        _Pragma("unroll") for (int c = 0; c < 3; c++) dst[3 * j + c] = i < n ? (src)[c * n + i] : 0.f;            \
      }                                                                                                           \
    }
#define LD_ENTRY(a, WS, WY, sv, yv)                                                                               \
    {                                                                                                             \
      const int hh_ = (last - 1 - (a) + MHIST) % MHIST;                                                           \
      if (SH_IN(a)) {                                                                                             \
        const int sl_ = SH_SLOT(a, hh_);                                                                          \
        if (WS) LD_VEC(sv, HS + sl_ * 3 * n);                                                                     \
        if (WY) LD_VEC(yv, HY + sl_ * 3 * n);                                                                     \
      } else {                                                                                                    \
        if (WS) LD_VEC(sv, S + hh_ * 3 * n);                                                                      \
        if (WY) LD_VEC(yv, Y + hh_ * 3 * n);                                                                      \
      }                                                                                                           \
    }
    float q[3 * SPT], g[3 * SPT], d[3 * SPT], gt[3 * SPT], rx[SPT], ry[SPT];
    int cnt[SPT];
#pragma unroll
    for (int j = 0; j < SPT; j++) {
      const int i = tid + j * bd;
#pragma unroll
      for (int c = 0; c < 3; c++) { q[3 * j + c] = i < n ? Q[3 * (off + i) + c] : 0.f; d[3 * j + c] = 0.f; }
      cnt[j] = 0;
    }
    // stage current positions, build lists, evaluate
#pragma unroll
    for (int j = 0; j < SPT; j++) {
      const int i = tid + j * bd;
      if (i < n) { C.sx[i] = q[3 * j]; C.sy[i] = q[3 * j + 1]; }
    }
    __syncthreads();
    rebuild(C, nbr, cnt, rx, ry);
    float E, mp;
    objective(q, d, 0.f, g, cnt, C, wallw, red, E, mp);
    int stored = 0, last = 0, it = 0, status = 0;
    float gamma = 0.2f, Ewin = E;
    for (it = 0; it < steps; it++) {
      if (mp < tol) { status = 1; break; }
      PCNT(6);
      PT(t_two);
      // two-loop recursion, v kept in d; entry of age jj has ring index hh = (last - 1 - jj) % M
#pragma unroll
      for (int k = 0; k < 3 * SPT; k++) d[k] = g[k];
      {
        float sv[3 * SPT], yv[3 * SPT];
#ifdef F_PREFETCH
        // software pipeline: entry jj+1 is loaded while the reduction of entry jj runs; loop 2 starts with the
        // entry loop 1 ended with (still in registers)
        if (stored > 0) LD_ENTRY(0, true, true, sv, yv);
#endif
        for (int jj = 0; jj < stored; jj++) {
          const int hh = (last - 1 - jj + MHIST) % MHIST;
#ifndef F_PREFETCH
          LD_ENTRY(jj, true, false, sv, yv);
#endif
          float z = 0.f;
#pragma unroll
          for (int j = 0; j < SPT; j++) {
            if (tid + j * bd < n) {
#pragma unroll
              for (int c = 0; c < 3; c++) z += sv[3 * j + c] * d[3 * j + c];
            }
          }
#ifdef F_PREFETCH
          float sn[3 * SPT], yn[3 * SPT];
          if (jj + 1 < stored) LD_ENTRY(jj + 1, true, true, sn, yn);
#endif
          z = bsum(z, red) * rho[hh];
          if (tid == 0) alph[hh] = z;
#ifndef F_PREFETCH
          LD_ENTRY(jj, false, true, sv, yv);
#endif
#pragma unroll
          for (int j = 0; j < SPT; j++) {
            if (tid + j * bd < n) {
#pragma unroll
              for (int c = 0; c < 3; c++) d[3 * j + c] -= z * yv[3 * j + c];
            }
          }
#ifdef F_PREFETCH
          if (jj + 1 < stored) {
#pragma unroll
            for (int k = 0; k < 3 * SPT; k++) { sv[k] = sn[k]; yv[k] = yn[k]; }
          }
#endif
        }
#pragma unroll
        for (int k = 0; k < 3 * SPT; k++) d[k] *= gamma;
#if !defined(F_FASTRED) && !defined(F_RED1)
        __syncthreads();
#endif
        for (int jj = stored - 1; jj >= 0; jj--) {
          const int hh = (last - 1 - jj + MHIST) % MHIST;
#ifndef F_PREFETCH
          LD_ENTRY(jj, false, true, sv, yv);
#endif
          float z = 0.f;
#pragma unroll
          for (int j = 0; j < SPT; j++) {
            if (tid + j * bd < n) {
#pragma unroll
              for (int c = 0; c < 3; c++) z += yv[3 * j + c] * d[3 * j + c];
            }
          }
#ifdef F_PREFETCH
          float sn[3 * SPT], yn[3 * SPT];
          if (jj > 0) LD_ENTRY(jj - 1, true, true, sn, yn);
#endif
          z = bsum(z, red) * rho[hh];
          const float a = alph[hh] - z;
#ifndef F_PREFETCH
          LD_ENTRY(jj, true, false, sv, yv);
#endif
#pragma unroll
          for (int j = 0; j < SPT; j++) {
            if (tid + j * bd < n) {
#pragma unroll
              for (int c = 0; c < 3; c++) d[3 * j + c] += a * sv[3 * j + c];
            }
          }
#ifdef F_PREFETCH
          if (jj > 0) {
#pragma unroll
            for (int k = 0; k < 3 * SPT; k++) { sv[k] = sn[k]; yv[k] = yn[k]; }
          }
#endif
        }
      }
      PADD(1, t_two);
      PT(t_dir);
      float slope = 0.f, dmax = 0.f, nothing = 0.f;
#pragma unroll
      for (int j = 0; j < SPT; j++) {
        const bool own = tid + j * bd < n;
#pragma unroll
        for (int c = 0; c < 3; c++) {
          const int k = 3 * j + c;
          d[k] = own ? -d[k] : 0.f;
          slope += g[k] * d[k];
          dmax = fmaxf(dmax, fabsf(d[k]));
        }
      }
      reduce3(slope, nothing, dmax, red);
      if (!(slope < -1e-30f)) {
        slope = 0.f; dmax = 0.f; nothing = 0.f;
#pragma unroll
        for (int k = 0; k < 3 * SPT; k++) { d[k] = -g[k]; slope -= g[k] * g[k]; dmax = fmaxf(dmax, fabsf(g[k])); }
        reduce3(slope, nothing, dmax, red);
        stored = 0;
        if (!(slope < 0.f)) { status = 2; break; }
      }
      float step = fminf(1.f, STEPCAP / fmaxf(1e-30f, dmax));
      float En = E, mpn = mp;
      bool ok = false;
      PADD(2, t_dir);
      PT(t_obj);
      for (int ls = 0; ls < LS_MAX; ls++) {
        PCNT(5);
        objective(q, d, step, gt, cnt, C, wallw, red, En, mpn);
        if (En <= E + 1e-4f * step * slope + LS_NOISE * E) { ok = true; break; }
        step *= 0.5f;
      }
      PADD(0, t_obj);
      if (!ok) { status = 2; break; }
      PT(t_acc);
      // accept: s = step*d, y = gt - g ; history written to ring slot `last` before the curvature test (relax2.cu)
#ifdef F_SHIST
      const int sl = full ? last : snext;         // smem: same ring slot (full) or the spare slot of the K+1 ring
#endif
      float sy = 0.f, yy = 0.f, disp = 0.f;
#pragma unroll
      for (int j = 0; j < SPT; j++) {
        const int i = tid + j * bd;
#pragma unroll
        for (int c = 0; c < 3; c++) {
          const int k = 3 * j + c;
          const float sk = step * d[k], yk = gt[k] - g[k];
          sy += sk * yk; yy += yk * yk;
          if (i < n) {
#ifdef F_SHIST
            if (!full) { S[(last * 3 + c) * n + i] = sk; Y[(last * 3 + c) * n + i] = yk; }
            if (K > 0) { HS[(sl * 3 + c) * n + i] = sk; HY[(sl * 3 + c) * n + i] = yk; }
#else
            S[(last * 3 + c) * n + i] = sk; Y[(last * 3 + c) * n + i] = yk;
#endif
          }
          q[k] += sk;
          g[k] = gt[k];
        }
        if (i < n) {
          const float dx = q[3 * j] - rx[j], dy = q[3 * j + 1] - ry[j];
          disp = fmaxf(disp, dx * dx + dy * dy);
        }
      }
      reduce3(sy, yy, disp, red);
      if (sy > 1e-20f * fmaxf(1.f, yy) && yy > 0.f) {
        if (tid == 0) rho[last] = 1.f / sy;
        gamma = sy / yy;
        last = (last + 1) % MHIST;
        stored = min(MHIST, stored + 1);
#ifdef F_SHIST
        snext = snext + 1 == KS ? 0 : snext + 1;
#endif
      }
      E = En; mp = mpn;
      PADD(3, t_acc);
      if (disp > REBUILD2) {      // smem holds the accepted positions (last evaluated trial)
        PT(t_rb);
        rebuild(C, nbr, cnt, rx, ry);
        PADD(4, t_rb);
      }
      if (stall_window > 0 && (it + 1) % stall_window == 0) {
        if (ecut[b] > 0.f && E > ecut[b]) { status = 3; it++; break; }   // early cut: this child cannot survive selection
        if (E > 0.97f * Ewin && mp > 100.f * tol) { status = 2; it++; break; }
        Ewin = E;
      }
    }
#undef SH_IN
#undef SH_SLOT
#pragma unroll
    for (int j = 0; j < SPT; j++) {
      const int i = tid + j * bd;
      if (i < n) {
#pragma unroll
        for (int c = 0; c < 3; c++) Q[3 * (off + i) + c] = q[3 * j + c];
      }
    }
    if (tid == 0) { out[4 * b] = E; out[4 * b + 1] = mp; out[4 * b + 2] = (float)it; out[4 * b + 3] = (float)status; }
    PADD(7, t_isl);
    __syncthreads();
  }
}