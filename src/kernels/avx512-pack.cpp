// Packing a weight once for the AVX-512 products, in the layouts their tiles read.

#include <immintrin.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "avx512.h"
#include "numeric.h"
#include "parallel.h"

namespace irodori {
namespace avx512 {

namespace {

// Widening half precision is exact, so vcvtph2ps gives f16_to_f32's values.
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
        // A Q8_0 row is whole blocks.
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

/** quantize() of n values, 16 at a time, and the sum of the int8 values. */
float quantize_row(const float * v, int64_t n, int8_t * q, int32_t * sum) {
    auto lanes = [](int64_t k) { return k >= 16 ? (__mmask16) 0xffff : (__mmask16) ((1u << k) - 1); };
    __m512 most = _mm512_setzero_ps();
    for (int64_t i = 0; i < n; i += 16) most = _mm512_max_ps(most, _mm512_abs_ps(_mm512_maskz_loadu_ps(lanes(n - i), v + i)));
    const float m = _mm512_reduce_max_ps(most);
    const __m512 inverse = _mm512_set1_ps(m > 0 ? 127.0f / m : 0.0f);
    __m512i total = _mm512_setzero_si512();
    for (int64_t i = 0; i < n; i += 16) {
        const __mmask16 l = lanes(n - i);
        const __m512i r = _mm512_cvt_roundps_epi32(_mm512_mul_ps(_mm512_maskz_loadu_ps(l, v + i), inverse),
                                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm512_mask_cvtepi32_storeu_epi8(q + i, l, r);
        total = _mm512_add_epi32(total, r);
    }
    *sum = _mm512_reduce_add_epi32(total);
    return m / 127.0f;
}

}  // namespace

/*
 * The layouts, so that a tile reads its weights in order, the channels past `out` zero:
 *   F32 and F16: [tap][tile][in][32];
 *   BF16: [tap][tile][in / 2][32][2], an input pair per 32-bit lane as vdpbf16ps takes it, `in` made even;
 *   int8: [tap][tile][in / 4][48][4], four inputs per lane as vpdpbusd takes them, `in` padded with zeros to whole
 *   blocks, with a scale and -128 times the sum of the values for each [tap][tile][48].
 */
void pack(const Source & w, Format format, Packed & p) {
    p.format = format;
    p.in = w.in;
    p.out = w.out;
    p.k = w.k;
    const int64_t col_tile = format == Format::Int8 ? kCols8 : kCols;
    const int64_t ot = format == Format::Int8 ? tiles8(w.out) : tiles(w.out);
    const int64_t in = w.in, nb = blocks(in), in2 = even(in);
    if (format == Format::F32 && w.type != DType::F32) throw std::logic_error("an F32 weight is packed from F32 alone");
    switch (format) {
        case Format::F32: p.store.assign((size_t) (w.k * ot * in * kCols) * 4, 0); break;
        case Format::F16: p.store.assign((size_t) (w.k * ot * in * kCols) * 2, 0); break;
        case Format::BF16: p.store.assign((size_t) (w.k * ot * in2 * kCols) * 2, 0); break;
        case Format::Int8:
            p.store.assign((size_t) (w.k * ot * nb * kBlock * kCols8), 0);
            p.scales.assign((size_t) (w.k * ot * kCols8), 0.0f);
            p.sums.assign(p.scales.size(), 0);
            break;
    }
    // Each tile of 32 output channels goes into panels of its own, so the tiles are shared out to the threads. Packed
    // on one thread a value at a time, v5-Small-MF's Q8_0 file loaded at int8 in 1.58 s under CPUQuota=150% with 2
    // threads, and in 0.55 s so (development machine, 2026-12-12). From disk, the page cache dropped, both took 4.55 s:
    // reading the file sets the pace, and asking the system to read it ahead gained nothing.
    parallel_for(w.k * ot, [&](int64_t job) {
        const int64_t tap = job / ot, tile = job % ot;
        std::vector<float> row((size_t) in);
        std::vector<int8_t> q((size_t) (nb * kBlock));
        for (int64_t o = tile * col_tile; o < std::min(w.out, (tile + 1) * col_tile); o++) {
            if (format == Format::F16 && w.type != DType::F16) {
                // vcvtps2ph rounds to nearest even and overflows to infinity, as f16_bits does.
                source_row(w, tap, o, row.data());
                uint16_t * panel = reinterpret_cast<uint16_t *>(p.store.data()) + (tap * ot + tile) * in * kCols + o % kCols;
                alignas(32) uint16_t h[16];
                int64_t i = 0;
                for (; i + 16 <= in; i += 16) {
                    _mm256_store_si256(reinterpret_cast<__m256i *>(h), _mm512_cvtps_ph(_mm512_loadu_ps(row.data() + i), _MM_FROUND_TO_NEAREST_INT));
                    for (int64_t m = 0; m < 16; m++) panel[(i + m) * kCols] = h[m];
                }
                for (; i < in; i++) panel[i * kCols] = f16_bits(row[(size_t) i]);
            } else if (format == Format::F32 || format == Format::F16) {
                const size_t size = format == Format::F32 ? 4 : 2;
                const size_t at = (size_t) (((tap * ot + tile) * in) * kCols + o % kCols);
                const size_t from = (size_t) ((tap * w.out + o) * in);
                for (int64_t i = 0; i < in; i++) {
                    std::memcpy(&p.store[(at + (size_t) (i * kCols)) * size], static_cast<const uint8_t *>(w.data) + (from + (size_t) i) * size, size);
                }
            } else if (format == Format::BF16) {
                source_row(w, tap, o, row.data());
                uint16_t * panel = reinterpret_cast<uint16_t *>(p.store.data()) + (tap * ot + tile) * in2 * kCols;
                for (int64_t i = 0; i < in; i++) panel[(i / 2 * kCols + o % kCols) * 2 + i % 2] = bf16_bits(row[(size_t) i]);
            } else {
                source_row(w, tap, o, row.data());
                int32_t sum;
                const float scale = quantize_row(row.data(), in, q.data(), &sum);
                for (int64_t j = 0; j < nb; j++) {
                    int8_t * panel = reinterpret_cast<int8_t *>(p.store.data()) + ((tap * ot + tile) * nb + j) * kBlock * kCols8;
                    for (int64_t i = 0; i < kBlock; i += 4) std::memcpy(panel + (i / 4 * kCols8 + o % kCols8) * 4, &q[(size_t) (j * kBlock + i)], 4);
                }
                p.scales[(size_t) ((tap * ot + tile) * kCols8 + o % kCols8)] = scale;
                p.sums[(size_t) ((tap * ot + tile) * kCols8 + o % kCols8)] = -128 * sum;
            }
        }
    });
    p.values = p.store.data();
}

}  // namespace avx512
}  // namespace irodori
