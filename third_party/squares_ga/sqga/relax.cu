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

__device__ __forceinline__ REAL sgnr(REAL x) { return (REAL)((x > (REAL)0) - (x < (REAL)0)); }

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
  __syncthreads();
}

__device__ __forceinline__ REAL block_sum(REAL a, REAL *sh) {
  REAL b = 0;
  block_reduce2<0>(a, b, sh);
  return a;
}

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

// energy + gradient; returns (E, maxpen) via block reduction
__device__ void objective(const REAL *q, REAL *g, const Isl &I, const int *nbr, const int *nnb,
                          REAL wallw, REAL *sh, REAL &E, REAL &mp) {
  REAL e = 0, m = 0;
  for (int i = threadIdx.x; i < I.n; i += blockDim.x) {
    const REAL x = q[3 * i], y = q[3 * i + 1], t = q[3 * i + 2];
    REAL s, c;
    sincos(t, &s, &c);
    REAL gx = 0, gy = 0, ga = 0;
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
      REAL sj, cj;
      sincos(q[3 * j + 2], &sj, &cj);
      const REAL cd = c * cj + s * sj, sd = c * sj - s * cj;
      const REAL rad = (REAL)0.5 * ((REAL)1 + fabs(cd) + fabs(sd));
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
      // dp/dxi = sg*ux[a]; dp/dthi = -rd - [a<2] sg * (d . du_a/dthi)
      gx += 2 * p * sg * ux[a];
      gy += 2 * p * sg * uy[a];
      REAL dth = -rd;
      if (a < 2) dth -= sg * (-dx * uy[a] + dy * ux[a]);
      ga += 2 * p * dth;
    }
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
extern "C" __global__ void relax(REAL *__restrict__ Q, const int *__restrict__ meta, const REAL *__restrict__ wh,
                                 REAL *__restrict__ work, REAL *__restrict__ hist, int *__restrict__ nbrs,
                                 int *__restrict__ nnbs, REAL *__restrict__ refs, REAL *__restrict__ out, int steps,
                                 REAL tol, REAL wallw, int stall_window) {
  extern __shared__ unsigned char smem_raw[];
  REAL *sh = reinterpret_cast<REAL *>(smem_raw);  // 66 REALs
  __shared__ REAL rho[MHIST], alph[MHIST];
  const int b = blockIdx.x, tid = threadIdx.x;
  Isl I;
  I.n = meta[2 * b];
  const int off = meta[2 * b + 1];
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
  objective(q, g, I, nbr, nnb, wallw, sh, E, mp);
  int stored = 0, last = 0, it = 0, status = 0;
  REAL gamma = (REAL)0.2;
  REAL Ewin = E;
  for (it = 0; it < steps; it++) {
    if (mp < tol) { status = 1; break; }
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
    REAL slope = 0, dmax = 0;
    for (int k = tid; k < d; k += blockDim.x) {
      dir[k] = -v[k];
      slope += g[k] * dir[k];
      dmax = max(dmax, fabs(dir[k]));
    }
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
    for (int ls = 0; ls < 12; ls++) {   // 12 halvings: beyond that the island has stalled (see relax2 profile)
      for (int k = tid; k < d; k += blockDim.x) qt[k] = q[k] + step * dir[k];
      __syncthreads();
      objective(qt, gt, I, nbr, nnb, wallw, sh, En, mpn);
      if (En <= E + (REAL)1e-4 * step * slope) { ok = true; break; }
      step *= (REAL)0.5;
    }
    if (!ok) { status = 2; break; }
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
    if (dm2 > REBUILD * REBUILD) {
      build_nbr(q, I.n, nbr, nnb, ref);
      objective(q, g, I, nbr, nnb, wallw, sh, E, mp);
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
  const int off = meta[2 * b + 1];
  I.hw = (REAL)0.5 * wh[2 * b];
  I.hh = (REAL)0.5 * wh[2 * b + 1];
  build_nbr(Q + 3 * off, I.n, nbrs + MAXNB * off, nnbs + off, refs + 2 * off);
  REAL E, mp;
  objective(Q + 3 * off, G + 3 * off, I, nbrs + MAXNB * off, nnbs + off, wallw, sh, E, mp);
  if (threadIdx.x == 0) { out[2 * b] = E; out[2 * b + 1] = mp; }
}