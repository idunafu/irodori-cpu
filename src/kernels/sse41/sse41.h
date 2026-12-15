#pragma once

#include <smmintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>

#include "kernels.h"
#include "numeric.h"

#if defined(__clang__)
#define IRODORI_SSE41_UNROLL _Pragma("unroll")
#else
#define IRODORI_SSE41_UNROLL _Pragma("GCC unroll 16")
#endif

namespace irodori::sse41 {

// 8 output channels = 2 XMM vectors, giving 5x8 tiles (10 acc + 2 w + 1 x + 2 tmp = 15/16 XMMs, zero spills).
constexpr int64_t kCols = 8;
constexpr int64_t kCols8 = 8;
constexpr int64_t kRows = 5;
constexpr int64_t kRows8 = 5;
constexpr int64_t kChunk = 90;  // divisible by 5 (18 tiles per chunk)

inline int64_t tiles(int64_t out) { return (out + kCols - 1) / kCols; }
inline int64_t tiles8(int64_t out) { return (out + kCols8 - 1) / kCols8; }
inline int64_t blocks(int64_t in) { return (in + kBlock - 1) / kBlock; }

/** One input of a product: output row r reads input row r + offset when lo <= r < hi, and zeros otherwise. */
struct Term {
    const void * x;
    int64_t offset, lo, hi;
    int64_t tap;
};

/** y[r * y_stride + o] = bias[o] + sum over terms of x[r + offset] times the tap's weight, for r < rows. */
struct Product {
    float * y;
    int64_t y_stride, rows;
    const Packed * w;
    const float * bias;
    const float * x_scales;  // int8: each input row's scale
    Term terms[8];
    int n_terms;
    int64_t y_from = 0;
};

void pack(const Source & w, Format format, Packed & p);
void conv1d(const float * x, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y);
void linear_group(const float * x, int64_t t, const LinearOut * outs, int n, const RmsModulate * mod, float * work);
void conv_transpose(const float * x, int64_t t, const Packed & w, const float * bias, int64_t stride, float * y);
void snake(const float * x, float * y, int64_t t, int64_t c, const float * alpha, const float * inv_alpha);
void snake_conv1d(const float * x, int64_t t, const Snake & s, float * work, const Packed & w, const float * bias,
                  int64_t dilation, float * y);
void snake_conv_transpose(const float * x, int64_t t, const Snake & s, float * work, const Packed & w, const float * bias,
                          int64_t stride, float * y);
float * residual_units(float * x, int64_t t, const ResidualUnit * us, int n, float * work);
void rms_norm_modulate(const float * x, int64_t rows, int64_t dim, float eps, const float * shift, const float * scale, float * y);

inline __m128 load_ps_tail(const float * p, int64_t rem) {
    if (rem >= 4) return _mm_loadu_ps(p);
    if (rem <= 0) return _mm_setzero_ps();
    alignas(16) float tmp[4] = {};
    for (int64_t i = 0; i < rem; i++) tmp[i] = p[i];
    return _mm_load_ps(tmp);
}

inline void store_ps_tail(float * p, int64_t rem, __m128 v) {
    if (rem >= 4) {
        _mm_storeu_ps(p, v);
    } else if (rem > 0) {
        alignas(16) float tmp[4];
        _mm_store_ps(tmp, v);
        for (int64_t i = 0; i < rem; i++) p[i] = tmp[i];
    }
}

inline __m128 abs_ps(__m128 v) { return _mm_andnot_ps(_mm_set1_ps(-0.0f), v); }

inline float hsum_ps(__m128 v) {
    const __m128 shuf = _mm_movehdup_ps(v);
    const __m128 sums = _mm_add_ps(v, shuf);
    return _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(shuf, sums)));
}

inline float hmax_ps(__m128 v) {
    v = _mm_max_ps(v, _mm_movehdup_ps(v));
    v = _mm_max_ps(v, _mm_movehl_ps(v, v));
    return _mm_cvtss_f32(v);
}

inline int32_t hsum_epi32(__m128i v) {
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0xB1));
    return _mm_cvtsi128_si32(v);
}

inline double hsum_pd(__m128d v) { return _mm_cvtsd_f64(_mm_add_sd(v, _mm_unpackhi_pd(v, v))); }

/** Exact IEEE-754 F16 -> F32 for 4 half values in the low 64 bits of `h4` (normals, signed zero, subnormals, inf, nan). */
inline __m128 cvtph_ps(__m128i h4) {
    const __m128i h = _mm_cvtepu16_epi32(h4);
    const __m128i sign = _mm_slli_epi32(_mm_and_si128(h, _mm_set1_epi32(0x8000)), 16);
    const __m128i abs_h = _mm_and_si128(h, _mm_set1_epi32(0x7fff));
    const __m128i exp_mask = _mm_set1_epi32(0x7c00);
    const __m128i exp_bits = _mm_and_si128(abs_h, exp_mask);
    const __m128i bias = _mm_set1_epi32(0x38000000);
    const __m128i is_inf_nan = _mm_cmpeq_epi32(exp_bits, exp_mask);
    const __m128i norm = _mm_add_epi32(_mm_slli_epi32(abs_h, 13), _mm_add_epi32(bias, _mm_and_si128(is_inf_nan, bias)));
    const __m128i is_zero_sub = _mm_cmpeq_epi32(exp_bits, _mm_setzero_si128());
    const __m128i sub = _mm_castps_si128(_mm_mul_ps(_mm_cvtepi32_ps(abs_h), _mm_set1_ps(5.9604644775390625e-8f)));
    const __m128i mag = _mm_blendv_epi8(norm, sub, is_zero_sub);
    return _mm_castsi128_ps(_mm_or_si128(sign, mag));
}

inline float rms_scale(const float * x, int64_t n, float eps) {
    __m128d s0 = _mm_setzero_pd(), s1 = _mm_setzero_pd();
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m128 v = _mm_loadu_ps(x + i);
        const __m128d a = _mm_cvtps_pd(v);
        const __m128d b = _mm_cvtps_pd(_mm_movehl_ps(v, v));
        s0 = _mm_add_pd(s0, _mm_mul_pd(a, a));
        s1 = _mm_add_pd(s1, _mm_mul_pd(b, b));
    }
    double sum = hsum_pd(_mm_add_pd(s0, s1));
    for (; i < n; i++) sum += (double) x[i] * x[i];
    return 1.0f / std::sqrt((float) (sum / (double) n) + eps);
}

/** A tile's input rows of a term: rows of the input, or `zeros` where a row falls outside it. */
template <int64_t R>
inline void term_rows(const Term & term, int64_t r0, int64_t nr, int64_t bytes, const void * zeros, const uint8_t * xr[R],
                      const float * scales = nullptr, const float * zero_scale = nullptr, const float ** xs = nullptr) {
    if (nr == R && r0 >= term.lo && r0 + R <= term.hi) {
        const int64_t first = r0 + term.offset;
        const auto * x = static_cast<const uint8_t *>(term.x) + first * bytes;
        IRODORI_SSE41_UNROLL for (int64_t rr = 0; rr < R; rr++) {
            xr[rr] = x + rr * bytes;
            if (xs) xs[rr] = scales + first + rr;
        }
        return;
    }
    for (int64_t rr = 0; rr < R; rr++) {
        const int64_t r = r0 + rr;
        const bool valid = rr < nr && r >= term.lo && r < term.hi;
        xr[rr] = valid ? static_cast<const uint8_t *>(term.x) + (r + term.offset) * bytes : static_cast<const uint8_t *>(zeros);
        if (xs) xs[rr] = valid ? scales + (r + term.offset) : zero_scale;
    }
}

/** Quantize `in` floats into `padded` signed int16s for pmaddwd. */
inline void quantize_input_values(const float * src, int64_t in, int64_t padded, float m, int16_t * out) {
    const __m128 inverse = _mm_set1_ps(m > 0 ? 127.0f / m : 0.0f);
    int64_t i = 0;
    for (; i + 8 <= in; i += 8) {
        const __m128i q0 = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(src + i), inverse));
        const __m128i q1 = _mm_cvtps_epi32(_mm_mul_ps(_mm_loadu_ps(src + i + 4), inverse));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(out + i), _mm_packs_epi32(q0, q1));
    }
    for (; i < padded; i += 8) {
        const __m128i q0 = _mm_cvtps_epi32(_mm_mul_ps(load_ps_tail(src + i, in - i), inverse));
        const __m128i q1 = _mm_cvtps_epi32(_mm_mul_ps(load_ps_tail(src + i + 4, in - (i + 4)), inverse));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(out + i), _mm_packs_epi32(q0, q1));
    }
}

inline void round_row(const Packed & w, const float * xr, int16_t * dst, float * scale) {
    const int64_t in = w.in, padded = blocks(in) * kBlock;
    __m128 most0 = _mm_setzero_ps(), most1 = _mm_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= in; i += 8) {
        most0 = _mm_max_ps(most0, abs_ps(_mm_loadu_ps(xr + i)));
        most1 = _mm_max_ps(most1, abs_ps(_mm_loadu_ps(xr + i + 4)));
    }
    for (; i < in; i += 4) most0 = _mm_max_ps(most0, abs_ps(load_ps_tail(xr + i, in - i)));
    const float m = hmax_ps(_mm_max_ps(most0, most1));
    quantize_input_values(xr, in, padded, m, dst);
    *scale = m / 127.0f;
}

inline void round_modulated_row(const Packed & w, const float * xr, const RmsModulate & mod, float * tmp,
                                int16_t * dst, float * scale) {
    const int64_t in = w.in, padded = blocks(in) * kBlock;
    const __m128 norm = _mm_set1_ps(rms_scale(xr, in, mod.eps));
    const __m128 one = _mm_set1_ps(1.0f);
    __m128 most0 = _mm_setzero_ps(), most1 = _mm_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= in; i += 8) {
        const __m128 y0 = _mm_add_ps(_mm_mul_ps(_mm_mul_ps(_mm_loadu_ps(xr + i), norm),
                                                _mm_add_ps(_mm_loadu_ps(mod.scale + i), one)),
                                     _mm_loadu_ps(mod.shift + i));
        const __m128 y1 = _mm_add_ps(_mm_mul_ps(_mm_mul_ps(_mm_loadu_ps(xr + i + 4), norm),
                                                _mm_add_ps(_mm_loadu_ps(mod.scale + i + 4), one)),
                                     _mm_loadu_ps(mod.shift + i + 4));
        _mm_storeu_ps(tmp + i, y0);
        _mm_storeu_ps(tmp + i + 4, y1);
        most0 = _mm_max_ps(most0, abs_ps(y0));
        most1 = _mm_max_ps(most1, abs_ps(y1));
    }
    for (; i < in; i += 4) {
        const int64_t rem = in - i;
        const __m128 xv = load_ps_tail(xr + i, rem);
        const __m128 sv = _mm_add_ps(load_ps_tail(mod.scale + i, rem), one);
        const __m128 sh = load_ps_tail(mod.shift + i, rem);
        const __m128 yv = _mm_add_ps(_mm_mul_ps(_mm_mul_ps(xv, norm), sv), sh);
        store_ps_tail(tmp + i, rem, yv);
        most0 = _mm_max_ps(most0, abs_ps(load_ps_tail(tmp + i, rem)));
    }
    const float m = hmax_ps(_mm_max_ps(most0, most1));
    quantize_input_values(tmp, in, padded, m, dst);
    *scale = m / 127.0f;
}

// sin^2 x for |x| below about 1e4: same minimax polynomial as avx512.h / avx2.h.
inline __m128 sin2_ps(__m128 x) {
    const __m128 qf = _mm_round_ps(_mm_mul_ps(x, _mm_set1_ps(0.63661977236758134f)),
                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m128i q = _mm_cvtps_epi32(qf);
    __m128 r = _mm_sub_ps(x, _mm_mul_ps(qf, _mm_set1_ps(1.5703125f)));
    r = _mm_sub_ps(r, _mm_mul_ps(qf, _mm_set1_ps(4.837512969970703125e-4f)));
    r = _mm_sub_ps(r, _mm_mul_ps(qf, _mm_set1_ps(7.54978995489188216e-8f)));
    const __m128 r2 = _mm_mul_ps(r, r);
    __m128 s = _mm_add_ps(_mm_mul_ps(r2, _mm_set1_ps(-1.9515295891e-4f)), _mm_set1_ps(8.3321608736e-3f));
    s = _mm_add_ps(_mm_mul_ps(s, r2), _mm_set1_ps(-1.6666654611e-1f));
    s = _mm_add_ps(_mm_mul_ps(_mm_mul_ps(s, r2), r), r);
    const __m128 s2 = _mm_mul_ps(s, s);
    const __m128 odd = _mm_castsi128_ps(_mm_slli_epi32(q, 31));
    return _mm_blendv_ps(s2, _mm_sub_ps(_mm_set1_ps(1.0f), s2), odd);
}

/** y[c] = the snake of x[c]; y may be x. Unrolled 2-way to interleave sin2_ps latency. */
inline void snake_row(const float * x, float * y, int64_t c, const Snake & s) {
    int64_t i = 0;
    for (; i + 8 <= c; i += 8) {
        const __m128 v0 = _mm_loadu_ps(x + i);
        const __m128 v1 = _mm_loadu_ps(x + i + 4);
        const __m128 s0 = sin2_ps(_mm_mul_ps(v0, _mm_loadu_ps(s.alpha + i)));
        const __m128 s1 = sin2_ps(_mm_mul_ps(v1, _mm_loadu_ps(s.alpha + i + 4)));
        _mm_storeu_ps(y + i, _mm_add_ps(_mm_mul_ps(s0, _mm_loadu_ps(s.inv_alpha + i)), v0));
        _mm_storeu_ps(y + i + 4, _mm_add_ps(_mm_mul_ps(s1, _mm_loadu_ps(s.inv_alpha + i + 4)), v1));
    }
    for (; i < c; i += 4) {
        const int64_t rem = c - i;
        const __m128 v = load_ps_tail(x + i, rem);
        const __m128 s2 = sin2_ps(_mm_mul_ps(v, load_ps_tail(s.alpha + i, rem)));
        store_ps_tail(y + i, rem, _mm_add_ps(_mm_mul_ps(s2, load_ps_tail(s.inv_alpha + i, rem)), v));
    }
}

inline void snake_round_row(const Packed & w, const float * xr, const Snake & s, float * tmp, int16_t * dst, float * scale) {
    const int64_t in = w.in, padded = blocks(in) * kBlock;
    __m128 most0 = _mm_setzero_ps(), most1 = _mm_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= in; i += 8) {
        const __m128 v0 = _mm_loadu_ps(xr + i);
        const __m128 v1 = _mm_loadu_ps(xr + i + 4);
        const __m128 s0 = sin2_ps(_mm_mul_ps(v0, _mm_loadu_ps(s.alpha + i)));
        const __m128 s1 = sin2_ps(_mm_mul_ps(v1, _mm_loadu_ps(s.alpha + i + 4)));
        const __m128 y0 = _mm_add_ps(_mm_mul_ps(s0, _mm_loadu_ps(s.inv_alpha + i)), v0);
        const __m128 y1 = _mm_add_ps(_mm_mul_ps(s1, _mm_loadu_ps(s.inv_alpha + i + 4)), v1);
        _mm_storeu_ps(tmp + i, y0);
        _mm_storeu_ps(tmp + i + 4, y1);
        most0 = _mm_max_ps(most0, abs_ps(y0));
        most1 = _mm_max_ps(most1, abs_ps(y1));
    }
    for (; i < in; i += 4) {
        const int64_t rem = in - i;
        const __m128 v = load_ps_tail(xr + i, rem);
        const __m128 s2 = sin2_ps(_mm_mul_ps(v, load_ps_tail(s.alpha + i, rem)));
        const __m128 y = _mm_add_ps(_mm_mul_ps(s2, load_ps_tail(s.inv_alpha + i, rem)), v);
        store_ps_tail(tmp + i, rem, y);
        most0 = _mm_max_ps(most0, abs_ps(load_ps_tail(tmp + i, rem)));
    }
    const float m = hmax_ps(_mm_max_ps(most0, most1));
    quantize_input_values(tmp, in, padded, m, dst);
    *scale = m / 127.0f;
}

inline void add_snake_round_row(const Packed & w, const float * xr, const float * a, float * yr, const Snake & s,
                                float * tmp, int16_t * dst, float * scale) {
    const int64_t in = w.in, padded = blocks(in) * kBlock;
    __m128 most0 = _mm_setzero_ps(), most1 = _mm_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= in; i += 8) {
        const __m128 v0 = _mm_add_ps(_mm_loadu_ps(xr + i), _mm_loadu_ps(a + i));
        const __m128 v1 = _mm_add_ps(_mm_loadu_ps(xr + i + 4), _mm_loadu_ps(a + i + 4));
        _mm_storeu_ps(yr + i, v0);
        _mm_storeu_ps(yr + i + 4, v1);
        const __m128 s0 = sin2_ps(_mm_mul_ps(v0, _mm_loadu_ps(s.alpha + i)));
        const __m128 s1 = sin2_ps(_mm_mul_ps(v1, _mm_loadu_ps(s.alpha + i + 4)));
        const __m128 y0 = _mm_add_ps(_mm_mul_ps(s0, _mm_loadu_ps(s.inv_alpha + i)), v0);
        const __m128 y1 = _mm_add_ps(_mm_mul_ps(s1, _mm_loadu_ps(s.inv_alpha + i + 4)), v1);
        _mm_storeu_ps(tmp + i, y0);
        _mm_storeu_ps(tmp + i + 4, y1);
        most0 = _mm_max_ps(most0, abs_ps(y0));
        most1 = _mm_max_ps(most1, abs_ps(y1));
    }
    for (; i < in; i += 4) {
        const int64_t rem = in - i;
        const __m128 v = _mm_add_ps(load_ps_tail(xr + i, rem), load_ps_tail(a + i, rem));
        store_ps_tail(yr + i, rem, v);
        const __m128 s2 = sin2_ps(_mm_mul_ps(v, load_ps_tail(s.alpha + i, rem)));
        const __m128 y = _mm_add_ps(_mm_mul_ps(s2, load_ps_tail(s.inv_alpha + i, rem)), v);
        store_ps_tail(tmp + i, rem, y);
        most0 = _mm_max_ps(most0, abs_ps(load_ps_tail(tmp + i, rem)));
    }
    const float m = hmax_ps(_mm_max_ps(most0, most1));
    quantize_input_values(tmp, in, padded, m, dst);
    *scale = m / 127.0f;
}

}  // namespace irodori::sse41
