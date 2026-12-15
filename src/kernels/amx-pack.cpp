// Packing BF16 and int8 weights into AMX tile layouts; F32 and F16 weights delegate to AVX-512.

#include <immintrin.h>

#include <algorithm>
#include <cstring>
#include <vector>

#include "amx.h"
#include "numeric.h"
#include "parallel.h"

namespace irodori {
namespace amx {

namespace {

void source_row(const Source & w, int64_t tap, int64_t o, float * row) {
    const int64_t at = (tap * w.out + o) * w.in;
    if (w.type == DType::F32) {
        std::copy(static_cast<const float *>(w.data) + at, static_cast<const float *>(w.data) + at + w.in, row);
    } else if (w.type == DType::F16) {
        const uint16_t * h = static_cast<const uint16_t *>(w.data) + at;
        int64_t i = 0;
        for (; i + 16 <= w.in; i += 16) _mm512_storeu_ps(row + i, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(h + i))));
        for (; i < w.in; i++) row[i] = f16_to_f32(h[i]);
    } else {
        const Q8Block * b = static_cast<const Q8Block *>(w.data) + at / kQ8Block;
        for (int64_t j = 0; j * kQ8Block < w.in; j++) {
            const __m512 scale = _mm512_set1_ps(f16_to_f32(b[j].d));
            for (int64_t i = 0; i < kQ8Block; i += 16) {
                const __m512 q = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b[j].q + i))));
                _mm512_storeu_ps(row + j * kQ8Block + i, _mm512_mul_ps(scale, q));
            }
        }
    }
}

float quantize_row(const float * v, int64_t n, int8_t * q) {
    __m512 most = _mm512_setzero_ps();
    for (int64_t i = 0; i < n; i += 16) most = _mm512_max_ps(most, _mm512_abs_ps(_mm512_maskz_loadu_ps(avx512::lanes(n - i), v + i)));
    const float m = _mm512_reduce_max_ps(most);
    const __m512 inverse = _mm512_set1_ps(m > 0 ? 127.0f / m : 0.0f);
    for (int64_t i = 0; i < n; i += 16) {
        const __mmask16 l = avx512::lanes(n - i);
        const __m512i r = _mm512_cvt_roundps_epi32(_mm512_mul_ps(_mm512_maskz_loadu_ps(l, v + i), inverse),
                                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm512_mask_cvtepi32_storeu_epi8(q + i, l, r);
    }
    return m / 127.0f;
}

}  // namespace

/*
 * Each 32-column panel stores two contiguous 1 KiB AMX B tiles per 64-byte K slice:
 *   BF16: [tap][tile_32][k_32][sub_2][16_pairs][16_cols][2] (in padded with zeros to a multiple of 32);
 *   int8: [tap][tile_32][k_64][sub_2][16_quads][16_cols][4] (in padded with zeros to a multiple of 64),
 *         with one scale per [tap][tile_32][32] and no sums (tdpbssd multiplies signed bytes directly).
 */
void pack(const Source & w, Format format, Packed & p) {
    if (format == Format::F32 || format == Format::F16) {
        avx512::pack(w, format, p);
        return;
    }
    p.format = format;
    p.in = w.in;
    p.out = w.out;
    p.k = w.k;
    const int64_t ot = tiles(w.out), in = w.in;
    const int64_t kb = format == Format::BF16 ? kblocks_bf16(in) : kblocks_int8(in);
    const int64_t padded = kb * (format == Format::BF16 ? kKBf16 : kKInt8);
    const size_t panel_bytes = (size_t) kb * 2048;
    p.store.reset(new uint8_t[(size_t) (w.k * ot) * panel_bytes]);
    p.sums.clear();
    if (format == Format::Int8) p.scales.assign((size_t) (w.k * ot * kCols), 0.0f);
    parallel_for(w.k * ot, [&](int64_t job) {
        const int64_t tap = job / ot, tile = job % ot;
        const int64_t first = tile * kCols, cols = std::min(kCols, w.out - first);
        uint8_t * panel = p.store.get() + (size_t) job * panel_bytes;
        if (cols < kCols || (format == Format::BF16 && padded != in)) std::memset(panel, 0, panel_bytes);
        std::vector<float> row((size_t) in);
        std::vector<int8_t> q(format == Format::Int8 ? (size_t) padded : 0, 0);
        for (int64_t o = 0; o < cols; o++) {
            const int64_t sub = o / 16, col = o % 16;
            source_row(w, tap, first + o, row.data());
            if (format == Format::BF16) {
                uint16_t * dst = reinterpret_cast<uint16_t *>(panel);
                alignas(32) uint16_t h[16];
                int64_t i = 0;
                for (; i + 16 <= in; i += 16) {
                    _mm256_store_si256(reinterpret_cast<__m256i *>(h), (__m256i) _mm512_cvtneps_pbh(_mm512_loadu_ps(row.data() + i)));
                    const int64_t k32 = i / 32;
                    uint16_t * base = dst + (k32 * 2 + sub) * 512 + col * 2;
                    const int64_t p0 = (i % 32) / 2;
                    for (int m = 0; m < 8; m++) std::memcpy(base + (p0 + m) * 32, h + 2 * m, 4);
                }
                for (; i < in; i++) {
                    const int64_t k32 = i / 32, kp = (i % 32) / 2;
                    dst[(k32 * 2 + sub) * 512 + (kp * 16 + col) * 2 + (i & 1)] = bf16_bits(row[(size_t) i]);
                }
            } else {
                const float scale = quantize_row(row.data(), in, q.data());
                for (int64_t k64 = 0; k64 < kb; k64++) {
                    uint8_t * base = panel + (k64 * 2 + sub) * 1024 + col * 4;
                    const int8_t * src = q.data() + k64 * 64;
                    for (int kg = 0; kg < 16; kg++) std::memcpy(base + kg * 64, src + kg * 4, 4);
                }
                p.scales[(size_t) (job * kCols + o)] = scale;
            }
        }
    });
    p.values = p.store.get();
}

}  // namespace amx
}  // namespace irodori
