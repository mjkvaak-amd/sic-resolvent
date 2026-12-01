// The algebra after the special values, on arrays of complex multi-precision
// numbers that stay on the device: products of resolvents picked by index, small
// matrices along one axis of an array (the group Fourier transform and the
// change between values and coordinates in Z[zeta_m]), rounding of coordinates
// to O_K with the conjugate value, and the step G(t) = W'(t) G(c) G(s) / Z'.
//
// Built three ways from this file, like qg.cpp:
//   hipcc    -DNL=..                                   -> libqa_gpu_NL.so
//   clang++  -DNL=.. -DQG_OMPT -fopenmp --offload-arch -> libqa_omp_NL.so
//   g++      -DNL=.. -fopenmp                          -> libqa_cpu_NL.so
// Each kernel is a small struct with operator()(i); the three builds differ only
// in how the loop over i is run and in how device memory is reached.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "mpgpu.h"

// the same number type with three times the limbs, as wide::mpf
enum { NLN = NL };
#undef NL
#define NL (3 * NLN)
namespace wide {
#include "mpcore.h"
}
#undef NL
#define NL NLN
enum { NW = 3 * NLN };

#if defined(__HIPCC__)
#define DEVM __host__ __device__
#else
#define DEVM
#endif

struct cpx {
    mpf re, im;
};

// Constants of one rounding batch (see qalg.py): with (u, t) the reduced basis of
// the lattice (a, b) -> (S (a + b w), a + b w'),
//   alpha = v KA, beta = v KB   coordinates of the target on (u, t)
//   U0, T0 = (first component of u, t) / S;  U1, T1 = second component of u, t
struct rconst {
    mpf KA, KB, acc, bound, imtol;
    wide::mpf U0, T0, U1, T1;
};

DEV wide::mpf widen(const mpf &a) {
    wide::mpf w;
    w.s = a.s;
    w.e = a.e;
    for (int i = 0; i < NW - NL; i++) w.m[i] = 0;
    for (int i = 0; i < NL; i++) w.m[NW - NL + i] = a.m[i];
    return w;
}

DEV mpf narrow(const wide::mpf &w) {
    mpf a;
    a.s = w.s;
    a.e = w.e;
    for (int i = 0; i < NL; i++) a.m[i] = w.m[NW - NL + i];
    return a;
}

DEV cpx c_mul(const cpx &a, const cpx &b) {
    cpx r;
    r.re = mp_sub(mp_mul(a.re, b.re), mp_mul(a.im, b.im));
    r.im = mp_add(mp_mul(a.re, b.im), mp_mul(a.im, b.re));
    return r;
}

DEV cpx c_div(const cpx &a, const cpx &b, const mpconst &C) {
    const mpf nrm = mp_inv(mp_add(mp_sqr(b.re), mp_sqr(b.im)), C);
    cpx r;
    r.re = mp_mul(mp_add(mp_mul(a.re, b.re), mp_mul(a.im, b.im)), nrm);
    r.im = mp_mul(mp_sub(mp_mul(a.im, b.re), mp_mul(a.re, b.im)), nrm);
    return r;
}

// ---------------------------------------------------------------- kernels
// Y[i] = sum_y M[a, y] X[i with digit y on the axis], a the digit of i on the
// axis (stride st, length q). The array may hold many such blocks side by side.
struct AxisK {
    const cpx *X;
    cpx *Y;
    const cpx *M;
    long st;
    int q;
    DEVM void operator()(long i) const {
        const int a = (int)((i / st) % q);
        const long base = i - (long)a * st;
        const cpx *row = M + (long)a * q;
        mpf re = mp_zero(), im = mp_zero();
        for (int y = 0; y < q; y++) {
            const cpx x = X[base + (long)y * st];
            const cpx w = row[y];
            re = mp_add(re, mp_sub(mp_mul(w.re, x.re), mp_mul(w.im, x.im)));
            im = mp_add(im, mp_add(mp_mul(w.re, x.im), mp_mul(w.im, x.re)));
        }
        Y[i].re = re;
        Y[i].im = im;
    }
};

// V[i] = A[ia[i]] B[ib[i]] (C[ic[i]])
struct ProdK {
    cpx *V;
    const cpx *A, *B, *C;
    const int32_t *ia, *ib, *ic;
    DEVM void operator()(long i) const {
        cpx v = c_mul(A[ia[i]], B[ib[i]]);
        if (C) v = c_mul(v, C[ic[i]]);
        V[i] = v;
    }
};

// E[i] = the larger binary exponent of the two parts of V[i] (|part| < 2^E), or
// a large negative number if V[i] = 0
struct ExpK {
    const cpx *V;
    int32_t *E;
    DEVM void operator()(long i) const {
        const cpx v = V[i];
        int32_t e = -(1 << 30);
        if (v.re.s) e = v.re.e;
        if (v.im.s && v.im.e > e) e = v.im.e;
        E[i] = e;
    }
};

// Rounding of a coordinate to a + b w in O_K and its conjugate a + b w'.
// flag: 1 not zero, 2 no element within the accuracy and the bound, 4 not real.
// Blocks of `per` numbers whose mask is set are zero without rounding.
struct RoundK {
    const cpx *V;
    cpx *O;
    int32_t *flag;
    const int8_t *mask;
    long per;
    const rconst *K;
    DEVM void operator()(long i) const {
        O[i].re = mp_zero();
        O[i].im = mp_zero();
        if (mask[i / per]) { flag[i] = 0; return; }
        const rconst &k = *K;
        const mpf v = V[i].re;
        int f = 0;
        if (V[i].im.s != 0 && mp_cmp_abs(V[i].im, k.imtol) > 0) f |= 4;
        const mpf cu = mp_rint(mp_mul(v, k.KA)), ct = mp_rint(mp_mul(v, k.KB));
        const wide::mpf wv = widen(v);
        const mpf one = mp_one(), mone = mp_neg(mp_one());
        int hit = 0;
        for (int trial = 0; trial < 9 && !hit; trial++) {       // (0, 0) first
            const int du = (trial % 3 + 1) % 3 - 1, dt = (trial / 3 + 1) % 3 - 1;
            const mpf a = du == 0 ? cu : mp_add(cu, du > 0 ? one : mone);
            const mpf b = dt == 0 ? ct : mp_add(ct, dt > 0 ? one : mone);
            const wide::mpf wa = widen(a), wb = widen(b);
            const wide::mpf first = wide::mp_sub(wide::mp_add(wide::mp_mul(wa, k.U0), wide::mp_mul(wb, k.T0)), wv);
            if (first.s != 0 && mp_cmp_abs(narrow(first), k.acc) > 0) continue;
            const wide::mpf second = wide::mp_add(wide::mp_mul(wa, k.U1), wide::mp_mul(wb, k.T1));
            if (second.s != 0 && mp_cmp_abs(narrow(second), k.bound) > 0) continue;
            hit = 1;
            O[i].re = narrow(second);
            if (a.s != 0 || b.s != 0) f |= 1;
        }
        if (!hit) f |= 2;
        flag[i] = f;
    }
};

// GH[it[i]] = W[it[i]] GH[ic[i]] GH[is[i]] / Z[i], except in masked blocks
struct SolveK {
    cpx *GH;
    const cpx *W, *Z;
    const int32_t *it, *ic, *is;
    const int8_t *mask;
    long per;
    const mpconst *C;
    int32_t *bad;
    DEVM void operator()(long i) const {
        if (mask[i / per]) return;
        const cpx z = Z[i];
        if (z.re.s == 0 && z.im.s == 0) { bad[0] = 1; return; }
        const int32_t t = it[i];
        GH[t] = c_div(c_mul(c_mul(W[t], GH[ic[i]]), GH[is[i]]), z, *C);
    }
};

// D[id[i]] = N[i] / G[ig[i]], except in masked blocks
struct DivK {
    cpx *D;
    const cpx *N, *G;
    const int32_t *id, *ig;
    const int8_t *mask;
    long per;
    const mpconst *C;
    int32_t *bad;
    DEVM void operator()(long i) const {
        if (mask[i / per]) return;
        const cpx g = G[ig[i]];
        if (g.re.s == 0 && g.im.s == 0) { bad[0] = 1; return; }
        D[id[i]] = c_div(N[i], g, *C);
    }
};

// D[idx[i]] = S[i]
struct ScatterK {
    cpx *D;
    const cpx *S;
    const int32_t *idx;
    DEVM void operator()(long i) const { D[idx[i]] = S[i]; }
};

// D[i] = S[idx[i]]
struct GatherK {
    cpx *D;
    const cpx *S;
    const int32_t *idx;
    DEVM void operator()(long i) const { D[i] = S[idx[i]]; }
};

// D[i] = 0
struct ZeroK {
    cpx *D;
    DEVM void operator()(long i) const { D[i].re = mp_zero(); D[i].im = mp_zero(); }
};

// ---------------------------------------------------------------- the three builds
#if defined(__HIPCC__)

static int dev_init(int device) {
    int n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess) return -1;
    if (device < 0 || device >= n) return -2;
    if (hipSetDevice(device) != hipSuccess) return -1;
    return n;
}
static void *dev_alloc(size_t bytes) {
    void *p = 0;
    return hipMalloc(&p, bytes) == hipSuccess ? p : 0;
}
static void dev_free(void *p) { (void)hipFree(p); }
static int dev_put(void *d, const void *h, size_t bytes) {
    return hipMemcpy(d, h, bytes, hipMemcpyHostToDevice) == hipSuccess ? 0 : -1;
}
static int dev_get(void *h, const void *d, size_t bytes) {
    return hipMemcpy(h, d, bytes, hipMemcpyDeviceToHost) == hipSuccess ? 0 : -1;
}

template <class F> __global__ void run_kernel(long count, F f) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) f(i);
}

template <class F> static int run(long count, const F &f) {
    if (count <= 0) return 0;
    const int block = 64;
    run_kernel<<<(unsigned)((count + block - 1) / block), block>>>(count, f);
    if (hipGetLastError() != hipSuccess) return -1;
    if (hipDeviceSynchronize() != hipSuccess) return -1;
    return 0;
}

extern "C" int qa_kind() { return 1; }

#elif defined(QG_OMPT)
#include <omp.h>

static int g_dev = 0;
static int dev_init(int device) {
    const int n = omp_get_num_devices();
    if (device < 0 || device >= n) return -2;
    g_dev = device;
    return n;
}
static void *dev_alloc(size_t bytes) { return omp_target_alloc(bytes, g_dev); }
static void dev_free(void *p) { omp_target_free(p, g_dev); }
static int dev_put(void *d, const void *h, size_t bytes) {
    return omp_target_memcpy(d, (void *)h, bytes, 0, 0, g_dev, omp_get_initial_device()) ? -1 : 0;
}
static int dev_get(void *h, const void *d, size_t bytes) {
    return omp_target_memcpy(h, (void *)d, bytes, 0, 0, omp_get_initial_device(), g_dev) ? -1 : 0;
}

template <class F> static int run(long count, const F &f) {
    const F g = f;                    // device pointers travel as plain values
#pragma omp target teams distribute parallel for device(g_dev) firstprivate(g)
    for (long i = 0; i < count; i++) g(i);
    return 0;
}

extern "C" int qa_kind() { return 2; }

#else

static int dev_init(int device) { (void)device; return 0; }
static void *dev_alloc(size_t bytes) { return malloc(bytes); }
static void dev_free(void *p) { free(p); }
static int dev_put(void *d, const void *h, size_t bytes) { memcpy(d, h, bytes); return 0; }
static int dev_get(void *h, const void *d, size_t bytes) { memcpy(h, d, bytes); return 0; }

template <class F> static int run(long count, const F &f) {
#pragma omp parallel for schedule(dynamic, 64)
    for (long i = 0; i < count; i++) f(i);
    return 0;
}

extern "C" int qa_kind() { return 0; }

#endif

// ---------------------------------------------------------------- the library
#define MAXH 4096
static void *H[MAXH];
static size_t HB[MAXH];
static mpconst *dC = 0;
static int32_t *dBad = 0;

static int ok(long h, size_t bytes) { return h >= 0 && h < MAXH && H[h] && bytes <= HB[h]; }

extern "C" int qa_init(const mpconst *C, int device) {
    const int n = dev_init(device);
    if (n < 0) return n;
    if (!dC) dC = (mpconst *)dev_alloc(sizeof(mpconst));
    if (!dBad) dBad = (int32_t *)dev_alloc(sizeof(int32_t));
    if (!dC || !dBad) return -4;
    if (dev_put(dC, C, sizeof(mpconst))) return -1;
    return n;
}

extern "C" int qa_sizes(int *out) {
    out[0] = (int)sizeof(mpf); out[1] = (int)sizeof(cpx); out[2] = (int)sizeof(rconst);
    out[3] = (int)sizeof(mpconst); out[4] = NL; out[5] = NW;
    return 0;
}

extern "C" long qa_alloc(long bytes) {
    for (long h = 0; h < MAXH; h++)
        if (!H[h]) {
            H[h] = dev_alloc(bytes > 0 ? (size_t)bytes : 8);
            if (!H[h]) return -4;
            HB[h] = (size_t)bytes;
            return h;
        }
    return -5;
}

extern "C" int qa_free(long h) {
    if (h < 0 || h >= MAXH || !H[h]) return -6;
    dev_free(H[h]);
    H[h] = 0;
    HB[h] = 0;
    return 0;
}

extern "C" int qa_put(long h, long off, const void *src, long bytes) {
    if (!ok(h, (size_t)(off + bytes))) return -6;
    return dev_put((char *)H[h] + off, src, (size_t)bytes);
}

extern "C" int qa_get(long h, long off, void *dst, long bytes) {
    if (!ok(h, (size_t)(off + bytes))) return -6;
    return dev_get(dst, (char *)H[h] + off, (size_t)bytes);
}

#define CPX(h) ((cpx *)H[h])
#define I32(h) ((int32_t *)H[h])
#define NEED(h, n, T) do { if (!ok(h, (size_t)(n) * sizeof(T))) return -6; } while (0)

extern "C" int qa_axis(long hX, long hY, long count, long hM, long st, int q) {
    NEED(hX, count, cpx); NEED(hY, count, cpx); NEED(hM, (long)q * q, cpx);
    if (hX == hY || count % (st * q)) return -7;
    AxisK k = {CPX(hX), CPX(hY), CPX(hM), st, q};
    return run(count, k);
}

extern "C" int qa_prod(long hV, long count, long hA, long hia, long hB, long hib, long hC, long hic) {
    NEED(hV, count, cpx); NEED(hia, count, int32_t); NEED(hib, count, int32_t);
    if (!ok(hA, 0) || !ok(hB, 0)) return -6;
    if (hC >= 0) { NEED(hic, count, int32_t); if (!ok(hC, 0)) return -6; }
    ProdK k = {CPX(hV), CPX(hA), CPX(hB), hC >= 0 ? CPX(hC) : 0, I32(hia), I32(hib), hC >= 0 ? I32(hic) : 0};
    return run(count, k);
}

extern "C" int qa_exps(long hV, long hE, long count) {
    NEED(hV, count, cpx); NEED(hE, count, int32_t);
    ExpK k = {CPX(hV), I32(hE)};
    return run(count, k);
}

extern "C" int qa_round(long hV, long hO, long hFlag, long hMask, long count, long per, long hK) {
    NEED(hV, count, cpx); NEED(hO, count, cpx); NEED(hFlag, count, int32_t);
    NEED(hMask, count / per, int8_t); NEED(hK, 1, rconst);
    if (count % per) return -7;
    RoundK k = {CPX(hV), CPX(hO), I32(hFlag), (const int8_t *)H[hMask], per, (const rconst *)H[hK]};
    return run(count, k);
}

static int clear_bad() { const int32_t z = 0; return dev_put(dBad, &z, sizeof z); }
static int read_bad() { int32_t b = 0; if (dev_get(&b, dBad, sizeof b)) return -1; return b ? -8 : 0; }

extern "C" int qa_solve(long hGH, long hW, long hit, long hic, long his, long hZ, long hMask, long count, long per) {
    NEED(hit, count, int32_t); NEED(hic, count, int32_t); NEED(his, count, int32_t);
    NEED(hZ, count, cpx); NEED(hMask, count / per, int8_t);
    if (!ok(hGH, 0) || !ok(hW, 0) || clear_bad()) return -6;
    SolveK k = {CPX(hGH), CPX(hW), CPX(hZ), I32(hit), I32(hic), I32(his), (const int8_t *)H[hMask], per, dC, dBad};
    const int rc = run(count, k);
    return rc ? rc : read_bad();
}

extern "C" int qa_divide(long hD, long hid, long hN, long hG, long hig, long hMask, long count, long per) {
    NEED(hid, count, int32_t); NEED(hig, count, int32_t); NEED(hN, count, cpx); NEED(hMask, count / per, int8_t);
    if (!ok(hD, 0) || !ok(hG, 0) || clear_bad()) return -6;
    DivK k = {CPX(hD), CPX(hN), CPX(hG), I32(hid), I32(hig), (const int8_t *)H[hMask], per, dC, dBad};
    const int rc = run(count, k);
    return rc ? rc : read_bad();
}

extern "C" int qa_scatter(long hD, long hidx, long hS, long count) {
    NEED(hidx, count, int32_t); NEED(hS, count, cpx);
    if (!ok(hD, 0)) return -6;
    ScatterK k = {CPX(hD), CPX(hS), I32(hidx)};
    return run(count, k);
}

extern "C" int qa_gather(long hD, long hS, long hidx, long count) {
    NEED(hidx, count, int32_t); NEED(hD, count, cpx);
    if (!ok(hS, 0)) return -6;
    GatherK k = {CPX(hD), CPX(hS), I32(hidx)};
    return run(count, k);
}

extern "C" int qa_zero(long hD, long count) {
    NEED(hD, count, cpx);
    ZeroK k = {CPX(hD)};
    return run(count, k);
}
