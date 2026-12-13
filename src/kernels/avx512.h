#pragma once

#include <immintrin.h>

#include <algorithm>

#include "kernels.h"
#include "numeric.h"

namespace irodori::avx512 {

// The packed weights' tiles of output channels, which pack() lays out and the products read.
// int8 uses 48-column tiles (3 ZMM vectors x 8 rows = 24 accumulators) for higher broadcast reuse; F32/F16/BF16 keep 32.
constexpr int64_t kCols = 32;
constexpr int64_t kCols8 = 48;

inline int64_t tiles(int64_t out) { return (out + kCols - 1) / kCols; }
inline int64_t tiles8(int64_t out) { return (out + kCols8 - 1) / kCols8; }
inline int64_t blocks(int64_t in) { return (in + kBlock - 1) / kBlock; }
inline int64_t even(int64_t in) { return (in + 1) / 2 * 2; }

void pack(const Source & w, Format format, Packed & p);

void conv1d(const float * x, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y);
void conv_transpose(const float * x, int64_t t, const Packed & w, const float * bias, int64_t stride, float * y);
void snake(const float * x, float * y, int64_t t, int64_t c, const float * alpha, const float * inv_alpha);
void snake_conv1d(const float * x, int64_t t, const Snake & s, float * work, const Packed & w, const float * bias,
                  int64_t dilation, float * y);
void snake_conv_transpose(const float * x, int64_t t, const Snake & s, float * work, const Packed & w, const float * bias,
                          int64_t stride, float * y);
void residual_units(float * x, int64_t t, const ResidualUnit * us, int n, float * work);

// sin^2 x for |x| below about 1e4: x - q pi/2 = r in three parts, then sin r by the minimax polynomial of Cephes's sinf
// on [-pi/4, pi/4], squared, and for odd q cos^2 r = 1 - sin^2 r, which is at least 1/2 there: one polynomial, where
// sin x needs sin r's and cos r's.
inline __m512 sin2_ps(__m512 x) {
    const __m512 qf = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(0.63661977236758134f)),
                                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512i q = _mm512_cvtps_epi32(qf);
    __m512 r = _mm512_fnmadd_ps(qf, _mm512_set1_ps(1.5703125f), x);
    r = _mm512_fnmadd_ps(qf, _mm512_set1_ps(4.837512969970703125e-4f), r);
    r = _mm512_fnmadd_ps(qf, _mm512_set1_ps(7.54978995489188216e-8f), r);
    const __m512 r2 = _mm512_mul_ps(r, r);
    __m512 s = _mm512_fmadd_ps(r2, _mm512_set1_ps(-1.9515295891e-4f), _mm512_set1_ps(8.3321608736e-3f));
    s = _mm512_fmadd_ps(s, r2, _mm512_set1_ps(-1.6666654611e-1f));
    s = _mm512_fmadd_ps(_mm512_mul_ps(s, r2), r, r);
    const __m512 s2 = _mm512_mul_ps(s, s);
    return _mm512_mask_sub_ps(s2, _mm512_test_epi32_mask(q, _mm512_set1_epi32(1)), _mm512_set1_ps(1.0f), s2);
}

/** y[c] = the snake of x[c]; y may be x. */
inline void snake_row(const float * x, float * y, int64_t c, const Snake & s) {
    for (int64_t i = 0; i < c; i += 16) {
        const __mmask16 m = c - i >= 16 ? (__mmask16) 0xffff : (__mmask16) ((1u << (c - i)) - 1);
        const __m512 v = _mm512_maskz_loadu_ps(m, x + i);
        const __m512 s2 = sin2_ps(_mm512_mul_ps(v, _mm512_maskz_loadu_ps(m, s.alpha + i)));
        _mm512_mask_storeu_ps(y + i, m, _mm512_fmadd_ps(s2, _mm512_maskz_loadu_ps(m, s.inv_alpha + i), v));
    }
}

}  // namespace irodori::avx512
