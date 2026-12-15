#pragma once

#include <immintrin.h>

#include "../avx512.h"
#include "kernels.h"
#include "numeric.h"

namespace irodori::amx {

// AMX tiles compute 16x16 outputs over 64-byte K slices: 64 signed int8 or 32 BF16 values per step.
// Each panel pairs two 16-column B tiles.
constexpr int64_t kCols = 32;
constexpr int64_t kKInt8 = 64;
constexpr int64_t kKBf16 = 32;

inline int64_t tiles(int64_t out) { return (out + kCols - 1) / kCols; }
inline int64_t kblocks_int8(int64_t in) { return (in + kKInt8 - 1) / kKInt8; }
inline int64_t kblocks_bf16(int64_t in) { return (in + kKBf16 - 1) / kKBf16; }

void pack(const Source & w, Format format, Packed & p);

void conv1d(const float * x, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y);
void linear_group(const float * x, int64_t t, const LinearOut * outs, int n, const RmsModulate * mod, float * work);
void conv_transpose(const float * x, int64_t t, const Packed & w, const float * bias, int64_t stride, float * y);
void snake_conv1d(const float * x, int64_t t, const Snake & s, float * work, const Packed & w, const float * bias,
                  int64_t dilation, float * y);
void snake_conv_transpose(const float * x, int64_t t, const Snake & s, float * work, const Packed & w, const float * bias,
                          int64_t stride, float * y);
float * residual_units(float * x, int64_t t, const ResidualUnit * us, int n, float * work);

/**
 * A row of an AMX product's input, with the exact same rounding as numeric.h: BF16 values padded with zeros to a
 * multiple of 32, or signed int8 values padded with zeros to a multiple of 64 (tdpbssd takes signed inputs directly,
 * with no +128 offset) and its scale into *scale.
 */
inline void round_row(const Packed & w, const float * xr, uint16_t * bf16, int8_t * s8, float * scale) {
    const int64_t in = w.in;
    if (w.format == Format::BF16) {
        const int64_t padded = kblocks_bf16(in) * kKBf16;
        int64_t i = 0;
        for (; i + 16 <= in; i += 16) {
            const __m256bh rounded = _mm512_cvtneps_pbh(_mm512_loadu_ps(xr + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(bf16 + i), (__m256i) rounded);
        }
        for (; i < in; i++) bf16[i] = bf16_bits(xr[i]);
        for (; i < padded; i++) bf16[i] = 0;
        return;
    }
    __m512 most = _mm512_setzero_ps();
    for (int64_t i = 0; i < in; i += 16) most = _mm512_max_ps(most, _mm512_abs_ps(_mm512_maskz_loadu_ps(avx512::lanes(in - i), xr + i)));
    const float m = _mm512_reduce_max_ps(most);
    const __m512 inverse = _mm512_set1_ps(m > 0 ? 127.0f / m : 0.0f);
    const int64_t padded = kblocks_int8(in) * kKInt8;
    for (int64_t i = 0; i < padded; i += 16) {
        const __m512 v = _mm512_maskz_loadu_ps(avx512::lanes(in - i), xr + i);
        const __m512i q = _mm512_cvt_roundps_epi32(_mm512_mul_ps(v, inverse), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(s8 + i), _mm512_cvtepi32_epi8(q));
    }
    *scale = m / 127.0f;
}

}  // namespace irodori::amx
