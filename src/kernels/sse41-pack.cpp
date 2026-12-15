// Packing a weight once for the SSE4.1 products, in the 8-column tile layouts their kernels read.

#include <smmintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "numeric.h"
#include "parallel.h"
#include "sse41.h"

namespace irodori {
namespace sse41 {

namespace {

float source_row_max(const Source & w, int64_t tap, int64_t o, float * row) {
    const int64_t at = (tap * w.out + o) * w.in;
    __m128 most = _mm_setzero_ps();
    if (w.type == DType::F32) {
        const float * src = static_cast<const float *>(w.data) + at;
        int64_t i = 0;
        for (; i + 4 <= w.in; i += 4) {
            const __m128 v = _mm_loadu_ps(src + i);
            _mm_storeu_ps(row + i, v);
            most = _mm_max_ps(most, abs_ps(v));
        }
        float m = hmax_ps(most);
        for (; i < w.in; i++) {
            row[i] = src[i];
            m = std::max(m, std::fabs(src[i]));
        }
        return m;
    }
    if (w.type == DType::F16) {
        const uint16_t * h = static_cast<const uint16_t *>(w.data) + at;
        int64_t i = 0;
        for (; i + 4 <= w.in; i += 4) {
            const __m128 v = cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(h + i)));
            _mm_storeu_ps(row + i, v);
            most = _mm_max_ps(most, abs_ps(v));
        }
        float m = hmax_ps(most);
        for (; i < w.in; i++) {
            const float v = f16_to_f32(h[i]);
            row[i] = v;
            m = std::max(m, std::fabs(v));
        }
        return m;
    }
    const Q8Block * b = static_cast<const Q8Block *>(w.data) + at / kQ8Block;
    for (int64_t j = 0; j * kQ8Block < w.in; j++) {
        const __m128 scale = _mm_set1_ps(f16_to_f32(b[j].d));
        for (int64_t i = 0; i < kQ8Block; i += 4) {
            int32_t four;
            std::memcpy(&four, b[j].q + i, 4);
            const __m128 q = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_cvtsi32_si128(four)));
            const __m128 v = _mm_mul_ps(scale, q);
            _mm_storeu_ps(row + j * kQ8Block + i, v);
            most = _mm_max_ps(most, abs_ps(v));
        }
    }
    return hmax_ps(most);
}

void source_row_f16(const Source & w, int64_t tap, int64_t o, uint16_t * dst) {
    const int64_t at = (tap * w.out + o) * w.in;
    if (w.type == DType::F16) {
        std::memcpy(dst, static_cast<const uint16_t *>(w.data) + at, (size_t) w.in * sizeof(uint16_t));
        return;
    }
    if (w.type == DType::F32) {
        const float * src = static_cast<const float *>(w.data) + at;
        for (int64_t i = 0; i < w.in; i++) dst[i] = f16_bits(src[i]);
        return;
    }
    const Q8Block * b = static_cast<const Q8Block *>(w.data) + at / kQ8Block;
    for (int64_t j = 0; j * kQ8Block < w.in; j++) {
        const float scale = f16_to_f32(b[j].d);
        for (int64_t i = 0; i < kQ8Block; i++) dst[j * kQ8Block + i] = f16_bits(scale * b[j].q[i]);
    }
}

// Transpose an 8x8 block of 16-bit elements: src[8][src_stride] -> dst[8][dst_stride].
inline void transpose_u16_8x8(const uint16_t * src, int64_t src_stride, uint16_t * dst, int64_t dst_stride) {
    __m128i pairs[8], quads[8];
    for (int r = 0; r < 8; r += 2) {
        const uint16_t * row = src + r * src_stride;
        const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i *>(row));
        const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(row + src_stride));
        pairs[r] = _mm_unpacklo_epi16(a, b);
        pairs[r + 1] = _mm_unpackhi_epi16(a, b);
    }
    for (int g : {0, 4}) {
        for (int j = 0; j < 2; j++) {
            quads[g + 2 * j] = _mm_unpacklo_epi32(pairs[g + j], pairs[g + j + 2]);
            quads[g + 2 * j + 1] = _mm_unpackhi_epi32(pairs[g + j], pairs[g + j + 2]);
        }
    }
    for (int j = 0; j < 4; j++) {
        uint16_t * row = dst + (2 * j) * dst_stride;
        _mm_storeu_si128(reinterpret_cast<__m128i *>(row), _mm_unpacklo_epi64(quads[j], quads[j + 4]));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(row + dst_stride), _mm_unpackhi_epi64(quads[j], quads[j + 4]));
    }
}

template <int64_t DstStride>
void transpose_u16_panel(const uint16_t * src, int64_t src_stride, int64_t rows, int64_t in, uint16_t * dst) {
    const int64_t in8 = in & ~int64_t{7};
    if (rows == DstStride) {
        for (int64_t i = 0; i < in8; i += 8) {
            transpose_u16_8x8(src + i, src_stride, dst + i * DstStride, DstStride);
        }
    } else {
        for (int64_t i = 0; i < in8; i += 8) {
            for (int64_t o = 0; o < rows; o++) {
                for (int64_t k = 0; k < 8; k++) dst[(i + k) * DstStride + o] = src[o * src_stride + i + k];
            }
        }
    }
    for (int64_t i = in8; i < in; i++) {
        for (int64_t o = 0; o < rows; o++) dst[i * DstStride + o] = src[o * src_stride + i];
    }
}

// Transpose a 4x4 block of 32-bit elements: src[4][src_stride] -> dst[4][dst_stride].
inline void transpose_u32_4x4(const uint32_t * src, int64_t src_stride, uint32_t * dst, int64_t dst_stride) {
    __m128 r0 = _mm_loadu_ps(reinterpret_cast<const float *>(src));
    __m128 r1 = _mm_loadu_ps(reinterpret_cast<const float *>(src + src_stride));
    __m128 r2 = _mm_loadu_ps(reinterpret_cast<const float *>(src + 2 * src_stride));
    __m128 r3 = _mm_loadu_ps(reinterpret_cast<const float *>(src + 3 * src_stride));
    _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
    _mm_storeu_ps(reinterpret_cast<float *>(dst), r0);
    _mm_storeu_ps(reinterpret_cast<float *>(dst + dst_stride), r1);
    _mm_storeu_ps(reinterpret_cast<float *>(dst + 2 * dst_stride), r2);
    _mm_storeu_ps(reinterpret_cast<float *>(dst + 3 * dst_stride), r3);
}

template <int64_t DstStride>
void transpose_u32_panel(const uint32_t * src, int64_t src_stride, int64_t rows, int64_t cols_u32, uint32_t * dst) {
    const int64_t rows4 = rows & ~int64_t{3}, cols4 = cols_u32 & ~int64_t{3};
    for (int64_t i = 0; i < cols4; i += 4) {
        for (int64_t o = 0; o < rows4; o += 4) {
            transpose_u32_4x4(src + o * src_stride + i, src_stride, dst + i * DstStride + o, DstStride);
        }
        for (int64_t o = rows4; o < rows; o++) {
            for (int64_t k = 0; k < 4; k++) dst[(i + k) * DstStride + o] = src[o * src_stride + i + k];
        }
    }
    for (int64_t i = cols4; i < cols_u32; i++) {
        for (int64_t o = 0; o < rows; o++) dst[i * DstStride + o] = src[o * src_stride + i];
    }
}

float quantize_row(const float * v, int64_t n, int64_t padded, float m, int8_t * q) {
    const __m128 inverse = _mm_set1_ps(m > 0 ? 127.0f / m : 0.0f);
    const __m128i zero = _mm_setzero_si128();
    int64_t i = 0;
    for (; i < n; i += 8) {
        const __m128i q0 = _mm_cvtps_epi32(_mm_mul_ps(load_ps_tail(v + i, n - i), inverse));
        const __m128i q1 = _mm_cvtps_epi32(_mm_mul_ps(load_ps_tail(v + i + 4, n - (i + 4)), inverse));
        const __m128i p8 = _mm_packs_epi16(_mm_packs_epi32(q0, q1), zero);
        _mm_storel_epi64(reinterpret_cast<__m128i *>(q + i), p8);
    }
    if (padded > i) std::memset(q + i, 0, (size_t) (padded - i));
    return m / 127.0f;
}

}  // namespace

/*
 * The layouts, so that a tile reads its weights in order, the channels past `out` zero:
 *   F32 and F16: [tap][tile][in][8];
 *   int8: [tap][tile][padded / 2][8][2], two inputs per 16-bit pair for pmovsxbw + pmaddwd.
 */
void pack(const Source & w, Format format, Packed & p) {
    if (format == Format::BF16) throw std::logic_error("BF16 is not supported by the SSE4.1 kernels");
    if (format == Format::F32 && w.type != DType::F32) throw std::logic_error("an F32 weight is packed from F32 alone");
    p.format = format;
    p.in = w.in;
    p.out = w.out;
    p.k = w.k;
    const int64_t col_tile = format == Format::Int8 ? kCols8 : kCols;
    const int64_t ot = format == Format::Int8 ? tiles8(w.out) : tiles(w.out);
    const int64_t in = w.in, padded = blocks(in) * kBlock;
    const int64_t bytes = format == Format::F32 ? in * 4 : format == Format::F16 ? in * 2 : padded;
    const size_t panel_bytes = (size_t) (col_tile * bytes);
    p.store.reset(new uint8_t[w.k * ot * panel_bytes]);
    if (format == Format::Int8) {
        p.scales.assign((size_t) (w.k * ot * kCols8), 0.0f);
        p.sums.clear();
    }
    parallel_for(w.k * ot, [&](int64_t job) {
        const int64_t tap = job / ot, tile = job % ot;
        const int64_t first = tile * col_tile, cols = std::min(col_tile, w.out - first);
        uint8_t * panel = p.store.get() + job * panel_bytes;
        if (cols < col_tile) std::memset(panel, 0, panel_bytes);
        if (format == Format::F32) {
            const auto * src = static_cast<const uint32_t *>(w.data) + (tap * w.out + first) * in;
            transpose_u32_panel<kCols>(src, in, cols, in, reinterpret_cast<uint32_t *>(panel));
            return;
        }
        if (format == Format::F16 && w.type == DType::F16) {
            const auto * src = static_cast<const uint16_t *>(w.data) + (tap * w.out + first) * in;
            transpose_u16_panel<kCols>(src, in, cols, in, reinterpret_cast<uint16_t *>(panel));
            return;
        }
        if (format == Format::F16) {
            thread_local std::vector<uint16_t> stage_u16;
            stage_u16.resize((size_t) (cols * in));
            for (int64_t o = 0; o < cols; o++) source_row_f16(w, tap, first + o, stage_u16.data() + o * in);
            transpose_u16_panel<kCols>(stage_u16.data(), in, cols, in, reinterpret_cast<uint16_t *>(panel));
            return;
        }
        thread_local std::vector<float> row;
        thread_local std::vector<int8_t> stage_q;
        row.resize((size_t) in);
        stage_q.resize((size_t) (cols * padded));
        for (int64_t o = 0; o < cols; o++) {
            const float m = source_row_max(w, tap, first + o, row.data());
            p.scales[(size_t) (job * kCols8 + o)] = quantize_row(row.data(), in, padded, m, stage_q.data() + o * padded);
        }
        transpose_u16_panel<kCols8>(reinterpret_cast<const uint16_t *>(stage_q.data()), padded / 2, cols, padded / 2,
                                    reinterpret_cast<uint16_t *>(panel));
    });
    p.values = p.store.get();
}

}  // namespace sse41
}  // namespace irodori
