// Library around logphi.h. Built three ways from this file:
//   hipcc    -DNL=..                                   -> libqg_gpu_NL.so  (HIP kernel on one GPU: the device given to qg_init)
//   clang++  -DNL=.. -DQG_OMPT -fopenmp --offload-arch -> libqg_omp_NL.so  (the same loop as an OpenMP target region:
//                                                          any GPU the compiler can offload to)
//   g++      -DNL=.. -fopenmp                          -> libqg_cpu_NL.so  (the same arithmetic on CPU threads)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "logphi.h"

#if defined(__HIPCC__)

__global__ void logphi_kernel(const qitem *in, qres *out, const mpconst *C, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    qitem it = in[i];
    qres r;
    logphi_one(it, *C, r);
    out[i] = r;
}

__global__ void op_kernel(int op, const mpf *a, const mpf *b, mpf *out, const mpconst *C, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const mpconst &c = *C;
    mpf x = a[i], y = b[i], r, t;
    switch (op) {
    case 0: r = mp_mul(x, y); break;
    case 1: r = mp_add(x, y); break;
    case 2: r = mp_sub(x, y); break;
    case 3: r = mp_inv(x, c); break;
    case 4: r = mp_exp(x, c); break;
    case 5: mp_sincos(x, c, r, t); break;
    case 6: mp_sincos(x, c, t, r); break;
    default: r = mp_mul_si(x, (int32_t)mp_to_d(y)); break;
    }
    out[i] = r;
}

static mpconst *dC = 0;
static qitem *dIn = 0;
static qres *dOut = 0;
static size_t cap = 0;

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); return -1; } } while (0)

extern "C" int qg_init(const mpconst *C, int device) {
    int ndev = 0;
    CHECK(hipGetDeviceCount(&ndev));
    if (device < 0 || device >= ndev) return -2;
    CHECK(hipSetDevice(device));
    if (!dC) CHECK(hipMalloc(&dC, sizeof(mpconst)));
    CHECK(hipMemcpy(dC, C, sizeof(mpconst), hipMemcpyHostToDevice));
    return ndev;
}

extern "C" int qg_logphi(int count, const qitem *in, qres *out, int block) {
    if (!dC) return -3;
    if ((size_t)count > cap) {
        if (dIn) { (void)hipFree(dIn); (void)hipFree(dOut); }
        cap = (size_t)count + count / 4 + 1024;
        CHECK(hipMalloc(&dIn, cap * sizeof(qitem)));
        CHECK(hipMalloc(&dOut, cap * sizeof(qres)));
    }
    CHECK(hipMemcpy(dIn, in, (size_t)count * sizeof(qitem), hipMemcpyHostToDevice));
    if (block <= 0) block = 64;
    logphi_kernel<<<(count + block - 1) / block, block>>>(dIn, dOut, dC, count);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    CHECK(hipMemcpy(out, dOut, (size_t)count * sizeof(qres), hipMemcpyDeviceToHost));
    return 0;
}

extern "C" int qg_op(int op, int count, const mpf *a, const mpf *b, mpf *out) {
    if (!dC) return -3;
    mpf *da, *db, *dout;
    size_t bytes = (size_t)count * sizeof(mpf);
    CHECK(hipMalloc(&da, bytes));
    CHECK(hipMalloc(&db, bytes));
    CHECK(hipMalloc(&dout, bytes));
    CHECK(hipMemcpy(da, a, bytes, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(db, b, bytes, hipMemcpyHostToDevice));
    op_kernel<<<(count + 63) / 64, 64>>>(op, da, db, dout, dC, count);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    CHECK(hipMemcpy(out, dout, bytes, hipMemcpyDeviceToHost));
    (void)hipFree(da); (void)hipFree(db); (void)hipFree(dout);
    return 0;
}

extern "C" int qg_muladd(int count, int reps, const mpf *a, const mpf *b, mpf *out);

__global__ void muladd_kernel(int reps, const mpf *a, const mpf *b, mpf *out, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    mpf x = a[i], y = b[i], acc = x;
    for (int r = 0; r < reps; r++) acc = mp_add(mp_mul(acc, y), x);
    out[i] = acc;
}

// acc <- acc * b + a, reps times: the cost of one multiplication and one sum
extern "C" int qg_muladd(int count, int reps, const mpf *a, const mpf *b, mpf *out) {
    mpf *da, *db, *dout;
    size_t bytes = (size_t)count * sizeof(mpf);
    CHECK(hipMalloc(&da, bytes));
    CHECK(hipMalloc(&db, bytes));
    CHECK(hipMalloc(&dout, bytes));
    CHECK(hipMemcpy(da, a, bytes, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(db, b, bytes, hipMemcpyHostToDevice));
    muladd_kernel<<<(count + 63) / 64, 64>>>(reps, da, db, dout, count);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    CHECK(hipMemcpy(out, dout, bytes, hipMemcpyDeviceToHost));
    (void)hipFree(da); (void)hipFree(db); (void)hipFree(dout);
    return 0;
}

extern "C" int qg_is_gpu() { return 1; }

#elif defined(QG_OMPT)
#include <omp.h>

// The same loops as OpenMP target regions. Nothing here names a vendor: the
// compiler decides what the device is (--offload-arch / -fopenmp-targets).
static mpconst hC;
static int have = 0, dev = 0;

extern "C" int qg_init(const mpconst *C, int device) {
    int ndev = omp_get_num_devices();
    if (device < 0 || device >= ndev) return -2;
    hC = *C; have = 1; dev = device;
    return ndev;
}

extern "C" int qg_logphi(int count, const qitem *in, qres *out, int block) {
    if (!have) return -3;
    (void)block;
    const mpconst *C = &hC;
#pragma omp target teams distribute parallel for device(dev) map(to: in[0:count], C[0:1]) map(from: out[0:count])
    for (int i = 0; i < count; i++) {
        qitem it = in[i];
        qres r;
        logphi_one(it, C[0], r);
        out[i] = r;
    }
    return 0;
}

extern "C" int qg_op(int op, int count, const mpf *a, const mpf *b, mpf *out) {
    if (!have) return -3;
    const mpconst *C = &hC;
#pragma omp target teams distribute parallel for device(dev) map(to: a[0:count], b[0:count], C[0:1]) map(from: out[0:count])
    for (int i = 0; i < count; i++) {
        const mpconst &c = C[0];
        mpf x = a[i], y = b[i], r, t;
        switch (op) {
        case 0: r = mp_mul(x, y); break;
        case 1: r = mp_add(x, y); break;
        case 2: r = mp_sub(x, y); break;
        case 3: r = mp_inv(x, c); break;
        case 4: r = mp_exp(x, c); break;
        case 5: mp_sincos(x, c, r, t); break;
        case 6: mp_sincos(x, c, t, r); break;
        default: r = mp_mul_si(x, (int32_t)mp_to_d(y)); break;
        }
        out[i] = r;
    }
    return 0;
}

extern "C" int qg_muladd(int count, int reps, const mpf *a, const mpf *b, mpf *out) {
#pragma omp target teams distribute parallel for device(dev) map(to: a[0:count], b[0:count]) map(from: out[0:count])
    for (int i = 0; i < count; i++) {
        mpf x = a[i], y = b[i], acc = x;
        for (int r = 0; r < reps; r++) acc = mp_add(mp_mul(acc, y), x);
        out[i] = acc;
    }
    return 0;
}

extern "C" int qg_is_gpu() { return 2; }

#else

static mpconst hC;
static int have = 0;

extern "C" int qg_init(const mpconst *C, int device) { (void)device; hC = *C; have = 1; return 0; }

extern "C" int qg_logphi(int count, const qitem *in, qres *out, int block) {
    if (!have) return -3;
    (void)block;
#pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < count; i++) logphi_one(in[i], hC, out[i]);
    return 0;
}

extern "C" int qg_op(int op, int count, const mpf *a, const mpf *b, mpf *out) {
    if (!have) return -3;
    for (int i = 0; i < count; i++) {
        mpf x = a[i], y = b[i], r, t;
        switch (op) {
        case 0: r = mp_mul(x, y); break;
        case 1: r = mp_add(x, y); break;
        case 2: r = mp_sub(x, y); break;
        case 3: r = mp_inv(x, hC); break;
        case 4: r = mp_exp(x, hC); break;
        case 5: mp_sincos(x, hC, r, t); break;
        case 6: mp_sincos(x, hC, t, r); break;
        default: r = mp_mul_si(x, (int32_t)mp_to_d(y)); break;
        }
        out[i] = r;
    }
    return 0;
}

extern "C" int qg_muladd(int count, int reps, const mpf *a, const mpf *b, mpf *out) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < count; i++) {
        mpf x = a[i], y = b[i], acc = x;
        for (int r = 0; r < reps; r++) acc = mp_add(mp_mul(acc, y), x);
        out[i] = acc;
    }
    return 0;
}

extern "C" int qg_is_gpu() { return 0; }

#endif

extern "C" int qg_nl() { return NL; }
extern "C" int qg_sizes(int *out) {
    out[0] = (int)sizeof(mpf); out[1] = (int)sizeof(mpconst); out[2] = (int)sizeof(qitem); out[3] = (int)sizeof(qres);
    return 0;
}

// Sum the results of each group (the factors of one special value) on the host.
// group[i] is the group of item i; a lost count above `limit` marks the group.
extern "C" int qg_sum(int count, const qres *res, const int32_t *group, int ngroups,
                      mpf *sre, mpf *sim, int32_t *worst) {
    for (int g = 0; g < ngroups; g++) { sre[g] = mp_zero(); sim[g] = mp_zero(); worst[g] = 0; }
    for (int i = 0; i < count; i++) {
        int g = group[i];
        sre[g] = mp_add(sre[g], res[i].re);
        sim[g] = mp_add(sim[g], res[i].im);
        if (res[i].lost > worst[g]) worst[g] = res[i].lost;
    }
    return 0;
}
