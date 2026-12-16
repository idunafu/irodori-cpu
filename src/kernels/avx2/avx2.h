#pragma once

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "kernels.h"
#include "numeric.h"

#if defined(__clang__)
#define IRODORI_AVX2_UNROLL _Pragma("unroll")
#else
#define IRODORI_AVX2_UNROLL _Pragma("GCC unroll 16")
#endif

namespace irodori::avx2 {

// 16 output channels = 2 YMM vectors:
//   - F32/F16/BF16/Q8_0: 6x16 (12 accumulators + 2 weight vectors + 1 input broadcast = 15/16 YMMs)
//   - AVX-VNNI int8:     5x16 (10 accumulators + 2 weight vectors + 1 input broadcast = 13/16 YMMs, spill-free)
//   - Pure AVX2 int8:    5x16 vpmovsxbw + vpmaddwd on int16 inputs (10 acc + 2 w + 2 x + 2 prod = 16/16 YMMs, spill-free)
// kChunk = 60 is divisible by 6 and 5, and keeps a chunk of intermediate codec activations in L2.
constexpr int64_t kCols = 16;
constexpr int64_t kCols8 = 16;
constexpr int64_t kRows = 6;
constexpr int64_t kRows8 = 5;
constexpr int64_t kChunk = 60;

// One Q8_0 block of 32 inputs across a 16-column output tile, transposed so 8 adjacent outputs load contiguously.
struct Q8Panel {
    uint16_t d[kCols];
    int8_t q[kQ8Block][kCols];
};
static_assert(sizeof(Q8Panel) == 544, "a Q8Panel is 16 scales plus 32x16 int8 weights");

inline int64_t tiles(int64_t out) { return (out + kCols - 1) / kCols; }
inline int64_t tiles8(int64_t out) { return (out + kCols8 - 1) / kCols8; }
inline int64_t blocks(int64_t in) { return (in + kBlock - 1) / kBlock; }
inline int64_t even(int64_t in) { return (in + 1) / 2 * 2; }

void pack(const Source & w, Format format, Packed & p);
#if defined(IRODORI_HAVE_AVX_VNNI)
void pack_vnni(const Source & w, Format format, Packed & p);
#endif
void snake(const float * x, float * y, int64_t t, int64_t c, const float * alpha, const float * inv_alpha);
void rms_norm_modulate(const float * x, int64_t rows, int64_t dim, float eps, const float * shift, const float * scale, float * y);
void release_products_scratch();
void release_codec_scratch();
void release_spectral_scratch();
void release_pack_scratch();
void release_bf16_attention();

inline __m256i lanes8(int64_t n) {
    static constexpr int32_t kMask[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
    const int64_t c = n <= 0 ? 0 : n >= 8 ? 8 : n;
    return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(kMask + 8 - c));
}

inline __m256 load_ps_tail(const float * p, int64_t rem) {
    if (rem >= 8) return _mm256_loadu_ps(p);
    if (rem <= 0) return _mm256_setzero_ps();
    return _mm256_maskload_ps(p, lanes8(rem));
}

inline void store_ps_tail(float * p, int64_t rem, __m256 v) {
    if (rem >= 8) {
        _mm256_storeu_ps(p, v);
    } else if (rem > 0) {
        _mm256_maskstore_ps(p, lanes8(rem), v);
    }
}

inline __m256 abs_ps(__m256 v) { return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v); }

inline float hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    const __m128 shuf = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, shuf);
    return _mm_cvtss_f32(_mm_add_ss(lo, _mm_movehl_ps(lo, lo)));
}

inline float hmax_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_max_ps(lo, hi);
    const __m128 shuf = _mm_movehdup_ps(lo);
    lo = _mm_max_ps(lo, shuf);
    return _mm_cvtss_f32(_mm_max_ss(lo, _mm_movehl_ps(lo, lo)));
}

inline int32_t hsum_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    lo = _mm_add_epi32(lo, hi);
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0xB1));
    return _mm_cvtsi128_si32(lo);
}

inline float rms_scale(const float * x, int64_t n, float eps) {
    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256d a = _mm256_cvtps_pd(_mm_loadu_ps(x + i));
        const __m256d b = _mm256_cvtps_pd(_mm_loadu_ps(x + i + 4));
        s0 = _mm256_fmadd_pd(a, a, s0);
        s1 = _mm256_fmadd_pd(b, b, s1);
    }
    const __m256d s = _mm256_add_pd(s0, s1);
    const __m128d lo = _mm_add_pd(_mm256_castpd256_pd128(s), _mm256_extractf128_pd(s, 1));
    double sum = _mm_cvtsd_f64(_mm_add_sd(lo, _mm_unpackhi_pd(lo, lo)));
    for (; i < n; i++) sum += (double) x[i] * x[i];
    return 1.0f / std::sqrt((float) (sum / (double) n) + eps);
}

// Round to nearest even as bf16_bits does, including denormals and quiet NaNs.
inline __m128i narrow(__m256 x) {
    const __m256i u = _mm256_castps_si256(x);
    const __m256i mag = _mm256_and_si256(u, _mm256_set1_epi32(0x7fffffff));
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    __m256i v = _mm256_add_epi32(u, _mm256_add_epi32(lsb, _mm256_set1_epi32(0x7fff)));
    const __m256i denorm = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x00800000), mag);
    v = _mm256_blendv_epi8(v, _mm256_and_si256(u, _mm256_set1_epi32(INT32_MIN)), denorm);
    const __m256i nan = _mm256_cmpgt_epi32(mag, _mm256_set1_epi32(0x7f800000));
    v = _mm256_blendv_epi8(v, _mm256_or_si256(u, _mm256_set1_epi32(0x400000)), nan);
    const __m256i shifted = _mm256_srli_epi32(v, 16);
    const __m256i packed = _mm256_packus_epi32(shifted, shifted);
    return _mm_unpacklo_epi64(_mm256_castsi256_si128(packed), _mm256_extracti128_si256(packed, 1));
}

inline __m256i pair_bf16(__m256 hi, __m256 lo) { return _mm256_set_m128i(narrow(hi), narrow(lo)); }

inline __m256 high(__m256i x) { return _mm256_castsi256_ps(_mm256_and_si256(x, _mm256_set1_epi32(-65536))); }

inline __m256 low(__m256i x) { return _mm256_castsi256_ps(_mm256_slli_epi32(x, 16)); }

// Match vdpbf16ps: high product added first, then low product.
inline __m256 dot_bf16(__m256 acc, __m256i a, __m256i b) {
    return _mm256_fmadd_ps(low(a), low(b), _mm256_fmadd_ps(high(a), high(b), acc));
}

// Quantize float32 row into unsigned bytes (q + 128) for AVX-VNNI, padded with 0x80 (q = 0) up to `padded`.
inline void quantize_u8(const float * src, int64_t in, int64_t padded, float m, uint8_t * u8) {
    const __m256 inverse = _mm256_set1_ps(m > 0 ? 127.0f / m : 0.0f);
    const __m256i zero = _mm256_setzero_si256();
    const __m128i offset = _mm_set1_epi8((char) 0x80);
    int64_t i = 0;
    for (; i + 16 <= in; i += 16) {
        const __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + i), inverse));
        const __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + i + 8), inverse));
        const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
        const __m128i p8 = _mm_packs_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(u8 + i), _mm_xor_si128(p8, offset));
    }
    for (; i < in; i += 8) {
        const __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(load_ps_tail(src + i, in - i), inverse));
        const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q, zero), 0xD8);
        const __m128i p8 = _mm_packs_epi16(_mm256_castsi256_si128(p16), _mm_setzero_si128());
        _mm_storel_epi64(reinterpret_cast<__m128i *>(u8 + i), _mm_xor_si128(p8, offset));
    }
    if (padded > i) std::memset(u8 + i, 0x80, (size_t) (padded - i));
}

// Quantize float32 row into signed int16 (values in [-127, 127]) for pure-AVX2 vpmaddwd, padded with 0 up to `padded`.
inline void quantize_i16(const float * src, int64_t in, int64_t padded, float m, int16_t * dst) {
    const __m256 inverse = _mm256_set1_ps(m > 0 ? 127.0f / m : 0.0f);
    const __m256i zero = _mm256_setzero_si256();
    int64_t i = 0;
    for (; i + 16 <= in; i += 16) {
        const __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + i), inverse));
        const __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + i + 8), inverse));
        const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), p16);
    }
    for (; i < in; i += 8) {
        const __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(load_ps_tail(src + i, in - i), inverse));
        const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q, zero), 0xD8);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), _mm256_castsi256_si128(p16));
    }
    if (padded > i) std::memset(dst + i, 0, (size_t) (padded - i) * sizeof(int16_t));
}

inline void quantize_int8_row(const float * src, int64_t in, int64_t padded, float m, void * dst, bool vnni) {
    if (vnni) quantize_u8(src, in, padded, m, static_cast<uint8_t *>(dst));
    else quantize_i16(src, in, padded, m, static_cast<int16_t *>(dst));
}

/**
 * A row of a product's input in the weight's format, by the same rounding as numeric.h's, so that the plain kernels
 * multiply the same values: BF16 pairs into bf16[even(in)], or int8 into q8 (u8 offset by 128 for AVX-VNNI, or signed
 * int16 for pure-AVX2 vpmaddwd), padded to whole blocks, and its scale into *scale.
 */
inline void round_row(const Packed & w, const float * xr, uint16_t * bf16, void * q8, bool vnni, float * scale) {
    const int64_t in = w.in;
    if (w.format == Format::BF16) {
        int64_t i = 0;
        for (; i + 8 <= in; i += 8) {
            _mm_storeu_si128(reinterpret_cast<__m128i *>(bf16 + i), narrow(_mm256_loadu_ps(xr + i)));
        }
        for (; i < in; i++) bf16[i] = bf16_bits(xr[i]);
        if (even(in) > in) bf16[in] = 0;
        return;
    }
    __m256 most0 = _mm256_setzero_ps(), most1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= in; i += 16) {
        most0 = _mm256_max_ps(most0, abs_ps(_mm256_loadu_ps(xr + i)));
        most1 = _mm256_max_ps(most1, abs_ps(_mm256_loadu_ps(xr + i + 8)));
    }
    for (; i < in; i += 8) most0 = _mm256_max_ps(most0, abs_ps(load_ps_tail(xr + i, in - i)));
    const float m = hmax_ps(_mm256_max_ps(most0, most1));
    quantize_int8_row(xr, in, blocks(in) * kBlock, m, q8, vnni);
    *scale = m / 127.0f;
}

/**
 * RMSNorm + AdaLN modulation fused directly into round_row(): BF16 converts in registers; int8 writes one L1 row
 * buffer `tmp` [in] while finding max(|y|). Matches rms_norm_modulate() followed by round_row() to the bit.
 */
inline void round_modulated_row(const Packed & w, const float * xr, const RmsModulate & mod, float * tmp,
                                uint16_t * bf16, void * q8, bool vnni, float * scale) {
    const int64_t in = w.in;
    const __m256 norm = _mm256_set1_ps(rms_scale(xr, in, mod.eps));
    const __m256 one = _mm256_set1_ps(1.0f);
    if (w.format == Format::BF16) {
        int64_t i = 0;
        for (; i + 8 <= in; i += 8) {
            const __m256 xv = _mm256_loadu_ps(xr + i);
            const __m256 sv = _mm256_add_ps(_mm256_loadu_ps(mod.scale + i), one);
            const __m256 sh = _mm256_loadu_ps(mod.shift + i);
            const __m256 yv = _mm256_fmadd_ps(_mm256_mul_ps(xv, norm), sv, sh);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(bf16 + i), narrow(yv));
        }
        if (i < in) {
            const int64_t rem = in - i;
            const __m256 xv = load_ps_tail(xr + i, rem);
            const __m256 sv = _mm256_add_ps(load_ps_tail(mod.scale + i, rem), one);
            const __m256 sh = load_ps_tail(mod.shift + i, rem);
            alignas(32) float tail[8];
            _mm256_store_ps(tail, _mm256_fmadd_ps(_mm256_mul_ps(xv, norm), sv, sh));
            for (int64_t k = 0; i + k < in; k++) bf16[i + k] = bf16_bits(tail[k]);
        }
        if (even(in) > in) bf16[in] = 0;
        return;
    }
    __m256 most0 = _mm256_setzero_ps(), most1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= in; i += 16) {
        const __m256 y0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(xr + i), norm),
                                          _mm256_add_ps(_mm256_loadu_ps(mod.scale + i), one), _mm256_loadu_ps(mod.shift + i));
        const __m256 y1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(xr + i + 8), norm),
                                          _mm256_add_ps(_mm256_loadu_ps(mod.scale + i + 8), one), _mm256_loadu_ps(mod.shift + i + 8));
        _mm256_storeu_ps(tmp + i, y0);
        _mm256_storeu_ps(tmp + i + 8, y1);
        most0 = _mm256_max_ps(most0, abs_ps(y0));
        most1 = _mm256_max_ps(most1, abs_ps(y1));
    }
    for (; i < in; i += 8) {
        const int64_t rem = in - i;
        const __m256 xv = load_ps_tail(xr + i, rem);
        const __m256 sv = _mm256_add_ps(load_ps_tail(mod.scale + i, rem), one);
        const __m256 sh = load_ps_tail(mod.shift + i, rem);
        __m256 yv = _mm256_fmadd_ps(_mm256_mul_ps(xv, norm), sv, sh);
        if (rem < 8) yv = _mm256_and_ps(yv, _mm256_castsi256_ps(lanes8(rem)));
        store_ps_tail(tmp + i, rem, yv);
        most0 = _mm256_max_ps(most0, abs_ps(yv));
    }
    const float m = hmax_ps(_mm256_max_ps(most0, most1));
    quantize_int8_row(tmp, in, blocks(in) * kBlock, m, q8, vnni);
    *scale = m / 127.0f;
}

// sin^2 x for |x| below about 1e4: x - q pi/2 = r in three parts, then Cephes's minimax sin polynomial squared,
// and 1 - sin^2 r for odd q.
inline __m256 sin2_ps(__m256 x) {
    const __m256 qf = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(0.63661977236758134f)),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256i q = _mm256_cvtps_epi32(qf);
    __m256 r = _mm256_fnmadd_ps(qf, _mm256_set1_ps(1.5703125f), x);
    r = _mm256_fnmadd_ps(qf, _mm256_set1_ps(4.837512969970703125e-4f), r);
    r = _mm256_fnmadd_ps(qf, _mm256_set1_ps(7.54978995489188216e-8f), r);
    const __m256 r2 = _mm256_mul_ps(r, r);
    __m256 s = _mm256_fmadd_ps(r2, _mm256_set1_ps(-1.9515295891e-4f), _mm256_set1_ps(8.3321608736e-3f));
    s = _mm256_fmadd_ps(s, r2, _mm256_set1_ps(-1.6666654611e-1f));
    s = _mm256_fmadd_ps(_mm256_mul_ps(s, r2), r, r);
    const __m256 s2 = _mm256_mul_ps(s, s);
    const __m256 odd = _mm256_castsi256_ps(_mm256_slli_epi32(q, 31));
    return _mm256_blendv_ps(s2, _mm256_sub_ps(_mm256_set1_ps(1.0f), s2), odd);
}

/** y[c] = the snake of x[c]; y may be x. Two vectors at a time so one sin2_ps runs while the other waits. */
inline void snake_row(const float * x, float * y, int64_t c, const Snake & s) {
    int64_t i = 0;
    for (; i + 16 <= c; i += 16) {
        const __m256 v0 = _mm256_loadu_ps(x + i);
        const __m256 v1 = _mm256_loadu_ps(x + i + 8);
        const __m256 s0 = sin2_ps(_mm256_mul_ps(v0, _mm256_loadu_ps(s.alpha + i)));
        const __m256 s1 = sin2_ps(_mm256_mul_ps(v1, _mm256_loadu_ps(s.alpha + i + 8)));
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(s0, _mm256_loadu_ps(s.inv_alpha + i), v0));
        _mm256_storeu_ps(y + i + 8, _mm256_fmadd_ps(s1, _mm256_loadu_ps(s.inv_alpha + i + 8), v1));
    }
    for (; i < c; i += 8) {
        const int64_t rem = c - i;
        const __m256 v = load_ps_tail(x + i, rem);
        const __m256 s2 = sin2_ps(_mm256_mul_ps(v, load_ps_tail(s.alpha + i, rem)));
        store_ps_tail(y + i, rem, _mm256_fmadd_ps(s2, load_ps_tail(s.inv_alpha + i, rem), v));
    }
}

template <bool Add>
inline void snake_round(const Packed & w, const float * xr, const float * a, float * yr, const Snake & s, float * tmp,
                        uint16_t * bf16, void * q8, bool vnni, float * scale) {
    const int64_t in = w.in;
    auto source_full = [&](int64_t i) {
        if constexpr (!Add) return _mm256_loadu_ps(xr + i);
        const __m256 v = _mm256_add_ps(_mm256_loadu_ps(xr + i), _mm256_loadu_ps(a + i));
        _mm256_storeu_ps(yr + i, v);
        return v;
    };
    auto source_tail = [&](int64_t i, int64_t rem) {
        if constexpr (!Add) return load_ps_tail(xr + i, rem);
        const __m256 v = _mm256_add_ps(load_ps_tail(xr + i, rem), load_ps_tail(a + i, rem));
        store_ps_tail(yr + i, rem, v);
        return v;
    };
    auto apply_full = [&](__m256 v, int64_t i) {
        const __m256 s2 = sin2_ps(_mm256_mul_ps(v, _mm256_loadu_ps(s.alpha + i)));
        return _mm256_fmadd_ps(s2, _mm256_loadu_ps(s.inv_alpha + i), v);
    };
    auto apply_tail = [&](__m256 v, int64_t i, int64_t rem) {
        const __m256 s2 = sin2_ps(_mm256_mul_ps(v, load_ps_tail(s.alpha + i, rem)));
        __m256 y = _mm256_fmadd_ps(s2, load_ps_tail(s.inv_alpha + i, rem), v);
        if (rem < 8) y = _mm256_and_ps(y, _mm256_castsi256_ps(lanes8(rem)));
        return y;
    };
    if (w.format == Format::BF16) {
        int64_t i = 0;
        for (; i + 16 <= in; i += 16) {
            const __m256 v0 = source_full(i), v1 = source_full(i + 8);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(bf16 + i), narrow(apply_full(v0, i)));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(bf16 + i + 8), narrow(apply_full(v1, i + 8)));
        }
        for (; i + 8 <= in; i += 8) {
            _mm_storeu_si128(reinterpret_cast<__m128i *>(bf16 + i), narrow(apply_full(source_full(i), i)));
        }
        if (i < in) {
            const int64_t rem = in - i;
            alignas(32) float tail[8];
            _mm256_store_ps(tail, apply_tail(source_tail(i, rem), i, rem));
            for (int64_t k = 0; i + k < in; k++) bf16[i + k] = bf16_bits(tail[k]);
        }
        if (even(in) > in) bf16[in] = 0;
        return;
    }
    __m256 most0 = _mm256_setzero_ps(), most1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= in; i += 16) {
        const __m256 v0 = source_full(i), v1 = source_full(i + 8);
        const __m256 y0 = apply_full(v0, i), y1 = apply_full(v1, i + 8);
        _mm256_storeu_ps(tmp + i, y0);
        _mm256_storeu_ps(tmp + i + 8, y1);
        most0 = _mm256_max_ps(most0, abs_ps(y0));
        most1 = _mm256_max_ps(most1, abs_ps(y1));
    }
    for (; i < in; i += 8) {
        const int64_t rem = in - i;
        const __m256 y = apply_tail(source_tail(i, rem), i, rem);
        store_ps_tail(tmp + i, rem, y);
        most0 = _mm256_max_ps(most0, abs_ps(y));
    }
    const float m = hmax_ps(_mm256_max_ps(most0, most1));
    quantize_int8_row(tmp, in, blocks(in) * kBlock, m, q8, vnni);
    *scale = m / 127.0f;
}

inline void snake_round_row(const Packed & w, const float * xr, const Snake & s, float * tmp, uint16_t * bf16, void * q8,
                            bool vnni, float * scale) {
    snake_round<false>(w, xr, nullptr, nullptr, s, tmp, bf16, q8, vnni, scale);
}

/** yr = xr + a, and the next unit's input rounded from the snake of yr. */
inline void add_snake_round_row(const Packed & w, const float * xr, const float * a, float * yr, const Snake & s, float * tmp,
                                uint16_t * bf16, void * q8, bool vnni, float * scale) {
    snake_round<true>(w, xr, a, yr, s, tmp, bf16, q8, vnni, scale);
}

}  // namespace irodori::avx2
