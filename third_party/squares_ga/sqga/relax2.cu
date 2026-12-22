// relax2: register-resident batched L-BFGS for unit squares in W x H rectangles (FP32 search kernel).
//
// vs relax.cu (profiled memory-bound: 78% DRAM, 37% excess sectors, 34-cycle L1TEX stalls):
//  * thread t owns squares i = t + j*blockDim (j < SPT); q, g, direction, trial gradient live in registers
//  * trial positions and cos/sin of every square are staged in shared memory once per evaluation, so pair
//    terms read neighbours from smem and never call sincos
//  * L-BFGS history in global memory, structure-of-arrays [M][3][n] (coalesced), optionally BF16
//  * neighbour lists uint16, layout [k][n] (coalesced); counts and rebuild reference in registers
//  * persistent grid: CTAs pull islands from an atomic work queue (no tail of idle SMs)
// Energy/gradient are identical to relax.cu (exact SAT penetration, quadratic penalties).

#ifndef SPT
#define SPT 1
#endif
#define MAXNB 28
#define MHIST 8
#define SKIN 0.5f
#define REBUILD2 0.01f      // (0.1)^2
#define STEPCAP 0.1f
#ifndef LS_MAX
#define LS_MAX 12          // max halvings: a 13th halving means the island has stalled (2^-13 steps); see prof_relax2.py
#endif
#ifndef LS_NOISE
#define LS_NOISE 0.f       // relative energy noise allowance in the Armijo test (FP32 rounding)
#endif

#ifdef HIST_BF16
#include <cuda_bf16.h>
typedef __nv_bfloat16 hist_t;
__device__ __forceinline__ float h2f(hist_t v) { return __bfloat162float(v); }
__device__ __forceinline__ hist_t f2h(float v) { return __float2bfloat16(v); }
#else
typedef float hist_t;
__device__ __forceinline__ float h2f(hist_t v) { return v; }
__device__ __forceinline__ hist_t f2h(float v) { return v; }
#endif

#ifdef PROF
__device__ unsigned long long PROFC[8];   // 0 objective, 1 two-loop, 2 direction/slope, 3 accept, 4 rebuild, 5 evals, 6 iters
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

// three-way reduction (sum a, sum b, max c) with two barriers; red holds 3*32+3 floats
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
  __syncthreads();
}
__device__ __forceinline__ float bsum(float a, float *red) { float b = 0.f, c = 0.f; reduce3(a, b, c, red); return a; }

struct Ctx {
  int n;
  float hw, hh;
  float *sx, *sy, *sc, *ss;          // smem: trial positions + cos/sin of all squares
  const unsigned short *nbr;         // [MAXNB][n]
};

// stage trial positions (q + step*d) of own squares into smem, then evaluate E, maxpen and own gradient gt
__device__ __forceinline__ void objective(const float (&q)[3 * SPT], const float (&d)[3 * SPT], float step,
                                          float (&gt)[3 * SPT], const int (&cnt)[SPT], const Ctx &C, float wallw,
                                          float *red, float &E, float &mp) {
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

// Q: AoS positions (island-centred frame) in/out; meta {n, off}; wh {W, H}; hist: per island 2*M*3*n hist_t at
// 6*M*off; nbrs: per island MAXNB*n at MAXNB*off; out {E, maxpen, iters, status}; counter: work queue head.
extern "C" __global__ void relax2(float *__restrict__ Q, const int *__restrict__ meta, const float *__restrict__ wh,
                                  hist_t *__restrict__ hist, unsigned short *__restrict__ nbrs, float *__restrict__ out,
                                  int *__restrict__ counter, int B, int steps, float tol, float wallw, int stall_window) {
  extern __shared__ float smem[];
  __shared__ float red[100];
  __shared__ float rho[MHIST], alph[MHIST];
  __shared__ int s_b;
  const int tid = threadIdx.x, bd = blockDim.x;
  while (true) {
    if (tid == 0) s_b = atomicAdd(counter, 1);
    __syncthreads();
    const int b = s_b;
    __syncthreads();
    if (b >= B) break;
    Ctx C;
    C.n = meta[2 * b];
    const int off = meta[2 * b + 1];
    C.hw = 0.5f * wh[2 * b];
    C.hh = 0.5f * wh[2 * b + 1];
    C.sx = smem; C.sy = smem + C.n; C.sc = smem + 2 * C.n; C.ss = smem + 3 * C.n;
    unsigned short *nbr = nbrs + (size_t)MAXNB * off;
    C.nbr = nbr;
    hist_t *S = hist + (size_t)6 * MHIST * off, *Y = S + (size_t)3 * MHIST * C.n;
    const int n = C.n;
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
      // two-loop recursion, v kept in d
#pragma unroll
      for (int k = 0; k < 3 * SPT; k++) d[k] = g[k];
      for (int jj = 0; jj < stored; jj++) {
        const int hh = (last - 1 - jj + MHIST) % MHIST;
        float z = 0.f;
#pragma unroll
        for (int j = 0; j < SPT; j++) {
          const int i = tid + j * bd;
          if (i < n) {
#pragma unroll
            for (int c = 0; c < 3; c++) z += h2f(S[(hh * 3 + c) * n + i]) * d[3 * j + c];
          }
        }
        z = bsum(z, red) * rho[hh];
        if (tid == 0) alph[hh] = z;
#pragma unroll
        for (int j = 0; j < SPT; j++) {
          const int i = tid + j * bd;
          if (i < n) {
#pragma unroll
            for (int c = 0; c < 3; c++) d[3 * j + c] -= z * h2f(Y[(hh * 3 + c) * n + i]);
          }
        }
      }
#pragma unroll
      for (int k = 0; k < 3 * SPT; k++) d[k] *= gamma;
      __syncthreads();
      for (int jj = stored - 1; jj >= 0; jj--) {
        const int hh = (last - 1 - jj + MHIST) % MHIST;
        float z = 0.f;
#pragma unroll
        for (int j = 0; j < SPT; j++) {
          const int i = tid + j * bd;
          if (i < n) {
#pragma unroll
            for (int c = 0; c < 3; c++) z += h2f(Y[(hh * 3 + c) * n + i]) * d[3 * j + c];
          }
        }
        z = bsum(z, red) * rho[hh];
        const float a = alph[hh] - z;
#pragma unroll
        for (int j = 0; j < SPT; j++) {
          const int i = tid + j * bd;
          if (i < n) {
#pragma unroll
            for (int c = 0; c < 3; c++) d[3 * j + c] += a * h2f(S[(hh * 3 + c) * n + i]);
          }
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
      // accept: s = step*d, y = gt - g ; history in SoA
      float sy = 0.f, yy = 0.f, disp = 0.f;
#pragma unroll
      for (int j = 0; j < SPT; j++) {
        const int i = tid + j * bd;
#pragma unroll
        for (int c = 0; c < 3; c++) {
          const int k = 3 * j + c;
          const float sk = step * d[k], yk = gt[k] - g[k];
          sy += sk * yk; yy += yk * yk;
          if (i < n) { S[(last * 3 + c) * n + i] = f2h(sk); Y[(last * 3 + c) * n + i] = f2h(yk); }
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
      }
      E = En; mp = mpn;
      PADD(3, t_acc);
      if (disp > REBUILD2) {      // smem holds the accepted positions (last evaluated trial)
        PT(t_rb);
        rebuild(C, nbr, cnt, rx, ry);
        PADD(4, t_rb);
      }
      if (stall_window > 0 && (it + 1) % stall_window == 0) {
        if (E > 0.97f * Ewin && mp > 100.f * tol) { status = 2; it++; break; }
        Ewin = E;
      }
    }
#pragma unroll
    for (int j = 0; j < SPT; j++) {
      const int i = tid + j * bd;
      if (i < n) {
#pragma unroll
        for (int c = 0; c < 3; c++) Q[3 * (off + i) + c] = q[3 * j + c];
      }
    }
    if (tid == 0) { out[4 * b] = E; out[4 * b + 1] = mp; out[4 * b + 2] = (float)it; out[4 * b + 3] = (float)status; }
    __syncthreads();
  }
}