/* Copyright 2026 ETH Zurich and the relayout authors.
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Element conversions for relayout's conversion kernels, one source for the host (C, OpenMP) and the
 * device (CUDA / HIP through NVRTC / hipRTC). Every narrow float format is stored as its bits and
 * narrowed from a double in one rounding (round to nearest, ties to even), as numpy's float16 and
 * ml_dtypes >= 0.7 (bfloat16, fp8) convert. Widening is exact. Formats: IEEE-like (an exponent field of
 * all ones is Inf / NaN: float16, bfloat16, float8_e5m2) and finite-only (all ones in exponent AND
 * mantissa is the only NaN, overflow is NaN: float8_e4m3fn), as numpy and ml_dtypes define them.
 */
#ifndef RELAYOUT_FP_H
#define RELAYOUT_FP_H

#if defined(__CUDACC_RTC__) || defined(__HIPCC_RTC__)
/* NVRTC and hipRTC compile without the C library's headers. */
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;
typedef int int32_t;
typedef short int16_t;
typedef signed char int8_t;
#else
#include <stdint.h>
#endif
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__CUDACC_RTC__) || defined(__HIPCC_RTC__)
#define RELAYOUT_HD __host__ __device__
#else
#define RELAYOUT_HD
#endif

/* The bits of a double and back, through a union: NVRTC has neither memcpy nor __builtin_memcpy, and C,
 * gcc, clang, nvcc and hipRTC all define union type punning. */
typedef union {
    double d;
    uint64_t u;
} relayout_double_bits;
static inline RELAYOUT_HD uint64_t relayout_bits_of(double x) {
    relayout_double_bits v;
    v.d = x;
    return v.u;
}
static inline RELAYOUT_HD double relayout_double_of(uint64_t u) {
    relayout_double_bits v;
    v.u = u;
    return v.d;
}

/* A float widened to double, NaN sign and payload kept as the host (x86, numpy) keeps them: a GPU's
 * float-to-double conversion returns its one canonical NaN instead. */
static inline RELAYOUT_HD double relayout_widen_float(float x) {
    union {
        float f;
        uint32_t u;
    } v;
    v.f = x;
    if ((v.u & 0x7fffffffu) <= 0x7f800000u) return (double)x;
    return relayout_double_of(((uint64_t)(v.u >> 31) << 63) | 0x7ff8000000000000ull |
                              ((uint64_t)(v.u & 0x7fffffu) << 29));
}

/* Python's floor division and remainder, for an index expression whose operand can be negative. */
static inline RELAYOUT_HD int64_t relayout_floordiv(int64_t a, int64_t b) {
    const int64_t q = a / b;
    return q - ((a % b != 0) && ((a < 0) != (b < 0)));
}
static inline RELAYOUT_HD int64_t relayout_floormod(int64_t a, int64_t b) {
    return a - b * relayout_floordiv(a, b);
}

typedef struct { float re, im; } relayout_c64;
typedef struct { double re, im; } relayout_c128;

static inline RELAYOUT_HD relayout_c64 relayout_make_c64(float re, float im) {
    relayout_c64 z;
    z.re = re;
    z.im = im;
    return z;
}

static inline RELAYOUT_HD relayout_c128 relayout_make_c128(double re, double im) {
    relayout_c128 z;
    z.re = re;
    z.im = im;
    return z;
}

/* 2**k as a double, for k in the normal range. */
static inline RELAYOUT_HD double relayout_pow2(int k) {
    return relayout_double_of((uint64_t)(k + 1023) << 52);
}

/* The bits of x in the format with ebits exponent bits, mbits mantissa bits, finite-only or not. */
static inline RELAYOUT_HD uint32_t relayout_narrow(double x, int ebits, int mbits, int finite) {
    uint64_t u = relayout_bits_of(x);
    uint32_t sign = (uint32_t)(u >> 63) << (ebits + mbits);
    uint64_t a = u & 0x7fffffffffffffffull;
    int bias = (1 << (ebits - 1)) - 1;
    uint32_t ones = (uint32_t)((1 << ebits) - 1) << mbits;
    uint32_t nan = finite ? ones | ((1u << mbits) - 1u) : ones | (1u << (mbits - 1));
    uint32_t inf = finite ? nan : ones;
    uint32_t largest = finite ? nan - 1u : ones - 1u;
    if (a >= 0x7ff0000000000000ull) return sign | (a > 0x7ff0000000000000ull ? nan : inf);
    if ((a >> 52) == 0) return sign; /* a double subnormal is far below every format's least step */
    int e = (int)(a >> 52) - 1023;
    uint64_t m = (a & 0xfffffffffffffull) | (1ull << 52);
    int shift = 52 - mbits + (e < 1 - bias ? 1 - bias - e : 0);
    if (shift > 54) return sign; /* below half the least subnormal */
    uint64_t r = m >> shift, rest = m & ((1ull << shift) - 1ull), half = 1ull << (shift - 1);
    if (rest > half || (rest == half && (r & 1ull))) r += 1ull;
    uint64_t bits = e < 1 - bias ? r : ((uint64_t)(e + bias - 1) << mbits) + r;
    return sign | (bits > largest ? inf : (uint32_t)bits);
}

/* The double the bits b of that format hold, exactly. */
static inline RELAYOUT_HD double relayout_widen(uint32_t b, int ebits, int mbits, int finite) {
    int bias = (1 << (ebits - 1)) - 1;
    uint32_t e = (b >> mbits) & ((1u << ebits) - 1u), m = b & ((1u << mbits) - 1u);
    double sign = (b >> (ebits + mbits)) & 1u ? -1.0 : 1.0;
    if (e == (1u << ebits) - 1u && (!finite || m == (1u << mbits) - 1u)) {
        uint64_t special = m || finite ? 0x7ff8000000000000ull : 0x7ff0000000000000ull;
        return sign * relayout_double_of(special);
    }
    if (e == 0) return sign * (double)m * relayout_pow2(1 - bias - mbits);
    return sign * (double)((1u << mbits) | m) * relayout_pow2((int)e - bias - mbits);
}

#endif
