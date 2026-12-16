// Packing a weight once for the AVX2 and AVX-VNNI products, in the layouts their tiles read.

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "avx2.h"
#include "numeric.h"
#include "parallel.h"

namespace irodori::avx2 {

namespace {

// Widening half precision is exact, so vcvtph2ps gives f16_to_f32's values; returns max(|row|) for int8 quantization.
float source_row_max(const Source & w, int64_t tap, int64_t o, float * row) {
    const int64_t at = (tap * w.out + o) * w.in;
    __m256 most = _mm256_setzero_ps();
    if (w.type == DType::F32) {
        const float * src = static_cast<const float *>(w.data) + at;
        int64_t i = 0;
        for (; i + 8 <= w.in; i += 8) {
            const __m256 v = _mm256_loadu_ps(src + i);
            _mm256_storeu_ps(row + i, v);
            most = _mm256_max_ps(most, abs_ps(v));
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
        for (; i + 8 <= w.in; i += 8) {
            const __m256 v = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(h + i)));
            _mm256_storeu_ps(row + i, v);
            most = _mm256_max_ps(most, abs_ps(v));
        }
        float m = hmax_ps(most);
        for (; i < w.in; i++) {
            const float v = f16_to_f32(h[i]);
            row[i] = v;
            m = std::max(m, std::fabs(v));
        }
        return m;
    }
    // A Q8_0 row is whole blocks.
    const Q8Block * b = static_cast<const Q8Block *>(w.data) + at / kQ8Block;
    for (int64_t j = 0; j * kQ8Block < w.in; j++) {
        const __m256 scale = _mm256_set1_ps(f16_to_f32(b[j].d));
        for (int64_t i = 0; i < kQ8Block; i += 8) {
            const __m256 q = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(b[j].q + i))));
            const __m256 v = _mm256_mul_ps(scale, q);
            _mm256_storeu_ps(row + j * kQ8Block + i, v);
            most = _mm256_max_ps(most, abs_ps(v));
        }
    }
    return hmax_ps(most);
}

// Convert one source row directly into F16 values in registers (vcvtps2ph matches f16_bits).
void source_row_f16(const Source & w, int64_t tap, int64_t o, uint16_t * dst) {
    const int64_t at = (tap * w.out + o) * w.in;
    if (w.type == DType::F16) {
        std::memcpy(dst, static_cast<const uint16_t *>(w.data) + at, (size_t) w.in * sizeof(uint16_t));
        return;
    }
    if (w.type == DType::F32) {
        const float * src = static_cast<const float *>(w.data) + at;
        int64_t i = 0;
        for (; i + 8 <= w.in; i += 8) {
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i),
                             _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT));
        }
        for (; i < w.in; i++) dst[i] = f16_bits(src[i]);
        return;
    }
    const Q8Block * b = static_cast<const Q8Block *>(w.data) + at / kQ8Block;
    for (int64_t j = 0; j * kQ8Block < w.in; j++) {
        const __m256 scale = _mm256_set1_ps(f16_to_f32(b[j].d));
        for (int64_t i = 0; i < kQ8Block; i += 8) {
            const __m256 q = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(b[j].q + i))));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + j * kQ8Block + i),
                             _mm256_cvtps_ph(_mm256_mul_ps(scale, q), _MM_FROUND_TO_NEAREST_INT));
        }
    }
}

// Convert one source row directly into BF16 values in registers.
void source_row_bf16(const Source & w, int64_t tap, int64_t o, uint16_t * dst, int64_t in2) {
    const int64_t at = (tap * w.out + o) * w.in;
    if (w.type == DType::F32) {
        const float * src = static_cast<const float *>(w.data) + at;
        int64_t i = 0;
        for (; i + 8 <= w.in; i += 8) {
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), narrow(_mm256_loadu_ps(src + i)));
        }
        for (; i < w.in; i++) dst[i] = bf16_bits(src[i]);
    } else if (w.type == DType::F16) {
        const uint16_t * h = static_cast<const uint16_t *>(w.data) + at;
        int64_t i = 0;
        for (; i + 8 <= w.in; i += 8) {
            const __m256 v = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(h + i)));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), narrow(v));
        }
        for (; i < w.in; i++) dst[i] = bf16_bits(f16_to_f32(h[i]));
    } else {
        const Q8Block * b = static_cast<const Q8Block *>(w.data) + at / kQ8Block;
        for (int64_t j = 0; j * kQ8Block < w.in; j++) {
            const __m256 scale = _mm256_set1_ps(f16_to_f32(b[j].d));
            for (int64_t i = 0; i < kQ8Block; i += 8) {
                const __m256 q = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(b[j].q + i))));
                _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + j * kQ8Block + i), narrow(_mm256_mul_ps(scale, q)));
            }
        }
    }
    if (in2 > w.in) dst[w.in] = 0;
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
    const int64_t rows8 = rows & ~int64_t{7}, in8 = in & ~int64_t{7};
    if (rows == DstStride) {
        for (int64_t i = 0; i < in8; i += 8) {
            for (int64_t o = 0; o < DstStride; o += 8) {
                transpose_u16_8x8(src + o * src_stride + i, src_stride, dst + i * DstStride + o, DstStride);
            }
        }
    } else {
        for (int64_t i = 0; i < in8; i += 8) {
            for (int64_t o = 0; o < rows8; o += 8) {
                transpose_u16_8x8(src + o * src_stride + i, src_stride, dst + i * DstStride + o, DstStride);
            }
            for (int64_t o = rows8; o < rows; o++) {
                for (int64_t k = 0; k < 8; k++) dst[(i + k) * DstStride + o] = src[o * src_stride + i + k];
            }
        }
    }
    for (int64_t i = in8; i < in; i++) {
        for (int64_t o = 0; o < rows; o++) dst[i * DstStride + o] = src[o * src_stride + i];
    }
}

// Transpose an 8x8 block of 32-bit elements: src[8][src_stride] -> dst[8][dst_stride].
inline void transpose_u32_8x8(const uint32_t * src, int64_t src_stride, uint32_t * dst, int64_t dst_stride) {
    __m256i r[8], t[8], u[8];
    for (int i = 0; i < 8; i++) r[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i * src_stride));
    for (int i = 0; i < 8; i += 2) {
        t[i] = _mm256_unpacklo_epi32(r[i], r[i + 1]);
        t[i + 1] = _mm256_unpackhi_epi32(r[i], r[i + 1]);
    }
    for (int g : {0, 4}) {
        for (int j = 0; j < 2; j++) {
            u[g + 2 * j] = _mm256_unpacklo_epi64(t[g + j], t[g + j + 2]);
            u[g + 2 * j + 1] = _mm256_unpackhi_epi64(t[g + j], t[g + j + 2]);
        }
    }
    for (int j = 0; j < 4; j++) {
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + j * dst_stride), _mm256_permute2x128_si256(u[j], u[j + 4], 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + (j + 4) * dst_stride), _mm256_permute2x128_si256(u[j], u[j + 4], 0x31));
    }
}

template <int64_t DstStride>
void transpose_u32_panel(const uint32_t * src, int64_t src_stride, int64_t rows, int64_t cols_u32, uint32_t * dst) {
    const int64_t rows8 = rows & ~int64_t{7}, cols8 = cols_u32 & ~int64_t{7};
    if (rows == DstStride) {
        for (int64_t i = 0; i < cols8; i += 8) {
            for (int64_t o = 0; o < DstStride; o += 8) {
                transpose_u32_8x8(src + o * src_stride + i, src_stride, dst + i * DstStride + o, DstStride);
            }
        }
    } else {
        for (int64_t i = 0; i < cols8; i += 8) {
            for (int64_t o = 0; o < rows8; o += 8) {
                transpose_u32_8x8(src + o * src_stride + i, src_stride, dst + i * DstStride + o, DstStride);
            }
            for (int64_t o = rows8; o < rows; o++) {
                for (int64_t k = 0; k < 8; k++) std::memcpy(dst + (i + k) * DstStride + o, src + o * src_stride + i + k, 4);
            }
        }
    }
    for (int64_t i = cols8; i < cols_u32; i++) {
        for (int64_t o = 0; o < rows; o++) std::memcpy(dst + i * DstStride + o, src + o * src_stride + i, 4);
    }
}

/** quantize() of n values given precomputed max(|v|), 8 at a time, and the sum of the int8 values. */
float quantize_row(const float * v, int64_t n, int64_t padded, float m, int8_t * q, int32_t * sum) {
    const __m256 inverse = _mm256_set1_ps(m > 0 ? 127.0f / m : 0.0f);
    const __m256i zero = _mm256_setzero_si256();
    __m256i total = _mm256_setzero_si256();
    int64_t i = 0;
    for (; i < n; i += 8) {
        const __m256 fv = load_ps_tail(v + i, n - i);
        const __m256i r = _mm256_cvtps_epi32(_mm256_mul_ps(fv, inverse));
        total = _mm256_add_epi32(total, r);
        const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(r, zero), 0xD8);
        const __m128i p8 = _mm_packs_epi16(_mm256_castsi256_si128(p16), _mm_setzero_si128());
        _mm_storel_epi64(reinterpret_cast<__m128i *>(q + i), p8);
    }
    if (padded > i) std::memset(q + i, 0, (size_t) (padded - i));
    *sum = hsum_epi32(total);
    return m / 127.0f;
}

// Transpose 16 rows of 32 int8 values (one Q8_0 block per output channel) into dst[32][16].
inline void transpose_u8_16x32(const Q8Block * src, int64_t nb, int64_t j, int8_t (*dst)[kCols]) {
    __m256i v[16], a[16], b[16], c[16];
    for (int r = 0; r < 16; r++) v[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src[r * nb + j].q));
    for (int r = 0; r < 16; r += 2) {
        a[r] = _mm256_unpacklo_epi8(v[r], v[r + 1]);
        a[r + 1] = _mm256_unpackhi_epi8(v[r], v[r + 1]);
    }
    for (int g = 0; g < 16; g += 4) {
        for (int k = 0; k < 2; k++) {
            b[g + 2 * k] = _mm256_unpacklo_epi16(a[g + k], a[g + k + 2]);
            b[g + 2 * k + 1] = _mm256_unpackhi_epi16(a[g + k], a[g + k + 2]);
        }
    }
    for (int g = 0; g < 16; g += 8) {
        for (int k = 0; k < 4; k++) {
            c[g + 2 * k] = _mm256_unpacklo_epi32(b[g + k], b[g + k + 4]);
            c[g + 2 * k + 1] = _mm256_unpackhi_epi32(b[g + k], b[g + k + 4]);
        }
    }
    for (int m = 0; m < 8; m++) {
        const __m256i lo = _mm256_unpacklo_epi64(c[m], c[m + 8]);
        const __m256i hi = _mm256_unpackhi_epi64(c[m], c[m + 8]);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst[2 * m]), _mm256_castsi256_si128(lo));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst[2 * m + 16]), _mm256_extracti128_si256(lo, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst[2 * m + 1]), _mm256_castsi256_si128(hi));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst[2 * m + 17]), _mm256_extracti128_si256(hi, 1));
    }
}

void pack_q8(const Source & w, Packed & p) {
    if (w.type != DType::Q8_0 || w.k != 1 || w.in % kQ8Block != 0) throw std::logic_error("Format::Q8_0 requires a Q8_0 linear layer");
    const int64_t ot = tiles(w.out), nb = w.in / kQ8Block;
    const auto * src = static_cast<const Q8Block *>(w.data);
    const size_t tile_bytes = (size_t) nb * sizeof(Q8Panel);
    p.store = allocate_pages<uint8_t>((size_t) ot * tile_bytes);
    parallel_for(ot, [&](int64_t tile) {
        const int64_t first = tile * kCols, cols = std::min(kCols, w.out - first);
        auto * dst = reinterpret_cast<Q8Panel *>(p.store.get() + (size_t) tile * tile_bytes);
        if (cols < kCols) std::memset(dst, 0, tile_bytes);
        const Q8Block * rows = src + first * nb;
        if (cols == kCols) {
            for (int64_t j = 0; j < nb; j++) {
                for (int64_t o = 0; o < kCols; o++) dst[j].d[o] = rows[o * nb + j].d;
                transpose_u8_16x32(rows, nb, j, dst[j].q);
            }
        } else {
            for (int64_t j = 0; j < nb; j++) {
                for (int64_t o = 0; o < cols; o++) {
                    const Q8Block & b = rows[o * nb + j];
                    dst[j].d[o] = b.d;
                    for (int64_t i = 0; i < kQ8Block; i++) dst[j].q[i][o] = b.q[i];
                }
            }
        }
    });
    p.values = p.store.get();
}

thread_local std::vector<uint16_t> t_stage_u16, t_stage_bf16;
thread_local std::vector<float> t_stage_row;
thread_local std::vector<int8_t> t_stage_q;

}  // namespace

void release_pack_scratch() {
    std::vector<uint16_t>().swap(t_stage_u16);
    std::vector<uint16_t>().swap(t_stage_bf16);
    std::vector<float>().swap(t_stage_row);
    std::vector<int8_t>().swap(t_stage_q);
}

/*
 * The layouts, so that a tile reads its weights in order, the channels past `out` zero:
 *   F32 and F16: [tap][tile][in][16];
 *   Q8_0: [tile][in / 32] of Q8Panel (16 F16 scales then [32][16] int8 weights), k = 1 alone;
 *   BF16: [tap][tile][in / 2][16][2], an input pair per 32-bit lane, `in` made even;
 *   int8 (pure AVX2): [tap][tile][in / 2][16][2], two inputs per 16-bit pair for vpmovsxbw + vpmaddwd;
 *   int8 (AVX-VNNI):  [tap][tile][in / 4][16][4], four inputs per 32-bit lane for vpdpbusd, plus sums = -128 * sum.
 */
void pack_impl(const Source & w, Format format, Packed & p, bool vnni) {
    p.format = format;
    p.in = w.in;
    p.out = w.out;
    p.k = w.k;
    if (format == Format::Q8_0) return pack_q8(w, p);
    if (format == Format::F32 && w.type != DType::F32) throw std::logic_error("an F32 weight is packed from F32 alone");
    const int64_t col_tile = format == Format::Int8 ? kCols8 : kCols;
    const int64_t ot = format == Format::Int8 ? tiles8(w.out) : tiles(w.out);
    const int64_t in = w.in, in2 = even(in), padded = blocks(in) * kBlock;
    const int64_t bytes = format == Format::F32 ? in * 4 : format == Format::F16 ? in * 2 : format == Format::BF16 ? in2 * 2 : padded;
    const size_t panel_bytes = (size_t) (col_tile * bytes);
    p.store = allocate_pages<uint8_t>((size_t) (w.k * ot) * panel_bytes);
    if (format == Format::Int8) {
        p.scales.assign((size_t) (w.k * ot * col_tile), 0.0f);
        if (vnni) p.sums.assign(p.scales.size(), 0);
        else p.sums.clear();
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
            t_stage_u16.resize((size_t) (cols * in));
            for (int64_t o = 0; o < cols; o++) source_row_f16(w, tap, first + o, t_stage_u16.data() + o * in);
            transpose_u16_panel<kCols>(t_stage_u16.data(), in, cols, in, reinterpret_cast<uint16_t *>(panel));
            return;
        }
        if (format == Format::BF16) {
            t_stage_bf16.resize((size_t) (cols * in2));
            for (int64_t o = 0; o < cols; o++) source_row_bf16(w, tap, first + o, t_stage_bf16.data() + o * in2, in2);
            transpose_u32_panel<kCols>(reinterpret_cast<const uint32_t *>(t_stage_bf16.data()), in2 / 2, cols, in2 / 2,
                                       reinterpret_cast<uint32_t *>(panel));
            return;
        }
        t_stage_row.resize((size_t) in);
        t_stage_q.resize((size_t) (cols * padded));
        for (int64_t o = 0; o < cols; o++) {
            const float m = source_row_max(w, tap, first + o, t_stage_row.data());
            int32_t sum = 0;
            const float scale = quantize_row(t_stage_row.data(), in, padded, m, t_stage_q.data() + o * padded, &sum);
            p.scales[(size_t) (job * col_tile + o)] = scale;
            if (vnni) p.sums[(size_t) (job * col_tile + o)] = -128 * sum;
        }
        if (vnni) {
            transpose_u32_panel<kCols8>(reinterpret_cast<const uint32_t *>(t_stage_q.data()), padded / 4, cols, padded / 4,
                                        reinterpret_cast<uint32_t *>(panel));
        } else {
            transpose_u16_panel<kCols8>(reinterpret_cast<const uint16_t *>(t_stage_q.data()), padded / 2, cols, padded / 2,
                                        reinterpret_cast<uint16_t *>(panel));
        }
    });
    p.values = p.store.get();
}

void pack(const Source & w, Format format, Packed & p) { pack_impl(w, format, p, false); }

#if defined(IRODORI_HAVE_AVX_VNNI)
void pack_vnni(const Source & w, Format format, Packed & p) { pack_impl(w, format, p, true); }
#endif

}  // namespace irodori::avx2
