// Multi-precision floating point for GPU kernels (and the host, for tests).
//
// A number is  s * (M / 2^(32 NL)) * 2^e  with M = sum m[i] 2^(32 i) and the top
// bit of m[NL-1] set (s = 0 is zero). All operations truncate; each is within
// about two units in the last place. Integer arithmetic only, so the host and
// the device give the same bits.
#pragma once
#include <stdint.h>

#ifndef NL
#define NL 16
#endif

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define DEV __host__ __device__ static inline
#else
#define DEV static inline
#endif

#define NFACT 192          // enough for about 600 digits

// The numbers and their operations: mpcore.h, written for the limb count NL. It can
// be included again inside a namespace with another NL (qa.cpp does, for the
// rounding step, which needs three times the working precision).
#include "mpcore.h"
