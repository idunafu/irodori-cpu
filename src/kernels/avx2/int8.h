#pragma once

#include <cstring>
#include <vector>

#include "products.h"

namespace irodori::avx2 {

// One tap (term j) of an int8 product over rows [r_begin, r_end) (at most kChunk rows so y stays in L1d).
// Keeping the tap loop outside the row loop keeps each tap's weight panel hot in L1d across all row tiles.
template <class Dot, int C, bool FirstTap>
void tap_int8_cols(const Product & p, int j, int64_t r_begin, int64_t r_end, int64_t t, int64_t cols,
                   const void * zeros, const float * zero_scale) {
    const Packed & w = *p.w;
    const int64_t ot = tiles8(w.out), padded = blocks(w.in) * kBlock;
    const Term & term = p.terms[j];
    const size_t at = (size_t) (term.tap * ot + t);
    const int8_t * wp = static_cast<const int8_t *>(w.values) + at * (size_t) padded * kCols8;

    int64_t rem[C];
    __m256 bias[C], cv[C];
    __m256i sum_init[C];
    IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) {
        rem[c] = std::min<int64_t>(8, cols - c * 8);
        if constexpr (FirstTap) bias[c] = load_ps_tail(p.bias + t * kCols8 + c * 8, rem[c]);
        cv[c] = _mm256_loadu_ps(w.scales.data() + at * kCols8 + c * 8);
        sum_init[c] = !Dot::offset ? _mm256_setzero_si256()
                                   : _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w.sums.data() + at * kCols8 + c * 8));
    }

    for (int64_t r0 = r_begin; r0 < r_end; r0 += Dot::rows) {
        const int64_t nr = std::min<int64_t>(Dot::rows, r_end - r0);
        __m256i iv[Dot::rows][C];
        IRODORI_AVX2_UNROLL for (int rr = 0; rr < Dot::rows; rr++) {
            IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) iv[rr][c] = sum_init[c];
        }
        const float * xs[Dot::rows];
        if (nr == Dot::rows && r0 >= term.lo && r0 + Dot::rows <= term.hi) {
            const int64_t first = r0 + term.offset;
            const uint8_t * xb = static_cast<const uint8_t *>(term.x) + first * padded;
            IRODORI_AVX2_UNROLL for (int rr = 0; rr < Dot::rows; rr++) xs[rr] = p.x_scales + first + rr;
            for (int64_t k = 0; k < padded; k += 4) {
                const int8_t * wk = wp + k * kCols8;
                __m256i wv[C];
                IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) {
                    wv[c] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wk + c * 32));
                }
                IRODORI_AVX2_UNROLL for (int rr = 0; rr < Dot::rows; rr++) {
                    int32_t four;
                    std::memcpy(&four, xb + rr * padded + k, 4);
                    const __m256i x4 = _mm256_set1_epi32(four);
                    IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) iv[rr][c] = Dot::add(iv[rr][c], x4, wv[c]);
                }
            }
        } else {
            const uint8_t * xr[Dot::rows];
            term_rows<Dot::rows>(term, r0, nr, padded, zeros, xr, p.x_scales, zero_scale, xs);
            for (int64_t k = 0; k < padded; k += 4) {
                const int8_t * wk = wp + k * kCols8;
                __m256i wv[C];
                IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) {
                    wv[c] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wk + c * 32));
                }
                IRODORI_AVX2_UNROLL for (int rr = 0; rr < Dot::rows; rr++) {
                    int32_t four;
                    std::memcpy(&four, xr[rr] + k, 4);
                    const __m256i x4 = _mm256_set1_epi32(four);
                    IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) iv[rr][c] = Dot::add(iv[rr][c], x4, wv[c]);
                }
            }
        }
        IRODORI_AVX2_UNROLL for (int rr = 0; rr < Dot::rows; rr++) {
            if (rr >= nr) break;
            const __m256 scale = _mm256_set1_ps(*xs[rr]);
            float * yr = p.y + (r0 + rr - p.y_from) * p.y_stride + t * kCols8;
            IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) {
                const __m256 base = FirstTap ? bias[c] : load_ps_tail(yr + c * 8, rem[c]);
                store_ps_tail(yr + c * 8, rem[c],
                              _mm256_fmadd_ps(_mm256_cvtepi32_ps(iv[rr][c]), _mm256_mul_ps(cv[c], scale), base));
            }
        }
    }
}

template <class Dot>
void run_int8_tile(const Product & p, int64_t r_begin, int64_t r_end, int64_t t, const void * zeros, const float * zero_scale) {
    const int64_t cols = std::min<int64_t>(kCols8, p.w->out - t * kCols8);
    if (p.n_terms <= 0 || r_begin >= r_end) return;
    const int64_t step = p.n_terms > 1 ? kChunk : (r_end - r_begin);
    for (int64_t rb = r_begin; rb < r_end; rb += step) {
        const int64_t re = std::min(r_end, rb + step);
        if (cols > 8) {
            tap_int8_cols<Dot, 2, true>(p, 0, rb, re, t, cols, zeros, zero_scale);
            for (int j = 1; j < p.n_terms; j++) tap_int8_cols<Dot, 2, false>(p, j, rb, re, t, cols, zeros, zero_scale);
        } else {
            tap_int8_cols<Dot, 1, true>(p, 0, rb, re, t, cols, zeros, zero_scale);
            for (int j = 1; j < p.n_terms; j++) tap_int8_cols<Dot, 1, false>(p, j, rb, re, t, cols, zeros, zero_scale);
        }
    }
}

// Reduce 4 x 8-lane int32 accumulators into a single 4-lane __m128i.
inline __m128i hsum4_epi32(__m256i a, __m256i b, __m256i c, __m256i d) {
    const __m256i h01 = _mm256_hadd_epi32(a, b);
    const __m256i h23 = _mm256_hadd_epi32(c, d);
    const __m256i h = _mm256_hadd_epi32(h01, h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
}

template <class Dot>
void out1_int8(const Product & p, int64_t r_begin, int64_t r_end, const void * zeros, const float * zero_scale) {
    const Packed & w = *p.w;
    const float bias0 = p.bias[0];
    const int64_t ot = tiles8(w.out), padded = blocks(w.in) * kBlock;
    const size_t flat_size = (size_t) p.n_terms * (size_t) padded;
    alignas(32) int8_t w_stack[8 * 128];
    std::vector<int8_t> w_heap;
    int8_t * w_flat = w_stack;
    if (flat_size > sizeof(w_stack)) {
        w_heap.resize(flat_size);
        w_flat = w_heap.data();
    }
    int32_t w_sum[8];
    float w_scale[8];
    for (int j = 0; j < p.n_terms; j++) {
        const size_t at = (size_t) (p.terms[j].tap * ot);
        const int8_t * wp = static_cast<const int8_t *>(w.values) + at * (size_t) padded * kCols8;
        int8_t * dst = w_flat + (size_t) j * (size_t) padded;
        for (int64_t k = 0; k < padded; k += 4) std::memcpy(dst + k, wp + k * kCols8, 4);
        w_sum[j] = w.sums[at * kCols8];
        w_scale[j] = w.scales[at * kCols8];
    }
    for (int64_t r = r_begin; r < r_end; r += 4) {
        const int64_t nr = std::min<int64_t>(4, r_end - r);
        float acc[4] = {bias0, bias0, bias0, bias0};
        for (int j = 0; j < p.n_terms; j++) {
            const Term & term = p.terms[j];
            const int8_t * wf = w_flat + (size_t) j * (size_t) padded;
            __m256i iv[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
            const float * xs[4];
            if (nr == 4 && r >= term.lo && r + 4 <= term.hi) {
                const int64_t first = r + term.offset;
                const uint8_t * xb = static_cast<const uint8_t *>(term.x) + first * padded;
                IRODORI_AVX2_UNROLL for (int rr = 0; rr < 4; rr++) xs[rr] = p.x_scales + first + rr;
                for (int64_t k = 0; k < padded; k += 32) {
                    const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wf + k));
                    IRODORI_AVX2_UNROLL for (int rr = 0; rr < 4; rr++) {
                        iv[rr] = Dot::add(iv[rr], _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb + rr * padded + k)), wv);
                    }
                }
            } else {
                const uint8_t * xr[4];
                term_rows<4>(term, r, nr, padded, zeros, xr, p.x_scales, zero_scale, xs);
                for (int64_t k = 0; k < padded; k += 32) {
                    const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wf + k));
                    IRODORI_AVX2_UNROLL for (int rr = 0; rr < 4; rr++) {
                        iv[rr] = Dot::add(iv[rr], _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xr[rr] + k)), wv);
                    }
                }
            }
            alignas(16) int32_t sums[4];
            _mm_store_si128(reinterpret_cast<__m128i *>(sums), hsum4_epi32(iv[0], iv[1], iv[2], iv[3]));
            const int32_t init = Dot::offset ? w_sum[j] : 0;
            const float ws = w_scale[j];
            IRODORI_AVX2_UNROLL for (int rr = 0; rr < 4; rr++) {
                if (rr >= nr) break;
                acc[rr] = std::fma((float) (init + sums[rr]), ws * (*xs[rr]), acc[rr]);
            }
        }
        for (int64_t rr = 0; rr < nr; rr++) p.y[r + rr - p.y_from] = acc[rr];
    }
}

// Pure-AVX2 int8 via vpmovsxbw + vpmaddwd on signed int16 inputs ([-127, 127]) and [tap][tile][padded/2][16][2]
// weights. 5x16 keeps all 10 accumulators in YMM registers with zero spills and never saturates even at +/-127.
template <int C, bool FirstTap>
void tap_int8_cols_pure(const Product & p, int j, int64_t r_begin, int64_t r_end, int64_t t, int64_t cols,
                        const void * zeros, const float * zero_scale) {
    constexpr int64_t kRowsPure = 5;
    const Packed & w = *p.w;
    const int64_t ot = tiles8(w.out), padded = blocks(w.in) * kBlock, bytes = padded * 2;
    const Term & term = p.terms[j];
    const size_t at = (size_t) (term.tap * ot + t);
    const int8_t * wp = static_cast<const int8_t *>(w.values) + at * (size_t) padded * kCols8;

    int64_t rem[C];
    __m256 bias[C], cv[C];
    IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) {
        rem[c] = std::min<int64_t>(8, cols - c * 8);
        if constexpr (FirstTap) bias[c] = load_ps_tail(p.bias + t * kCols8 + c * 8, rem[c]);
        cv[c] = _mm256_loadu_ps(w.scales.data() + at * kCols8 + c * 8);
    }

    for (int64_t r0 = r_begin; r0 < r_end; r0 += kRowsPure) {
        const int64_t nr = std::min<int64_t>(kRowsPure, r_end - r0);
        __m256i iv[kRowsPure][C];
        IRODORI_AVX2_UNROLL for (int rr = 0; rr < kRowsPure; rr++) {
            IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) iv[rr][c] = _mm256_setzero_si256();
        }
        const float * xs[kRowsPure];
        if (nr == kRowsPure && r0 >= term.lo && r0 + kRowsPure <= term.hi) {
            const int64_t first = r0 + term.offset;
            const int16_t * xb = static_cast<const int16_t *>(term.x) + first * padded;
            IRODORI_AVX2_UNROLL for (int rr = 0; rr < kRowsPure; rr++) xs[rr] = p.x_scales + first + rr;
            for (int64_t k = 0; k < padded; k += 2) {
                const int8_t * wk = wp + k * kCols8;
                __m256i wv[C];
                IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) {
                    wv[c] = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wk + c * 16)));
                }
                IRODORI_AVX2_UNROLL for (int rr = 0; rr < kRowsPure; rr++) {
                    int32_t pair;
                    std::memcpy(&pair, xb + rr * padded + k, 4);
                    const __m256i x2 = _mm256_set1_epi32(pair);
                    IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) {
                        iv[rr][c] = _mm256_add_epi32(iv[rr][c], _mm256_madd_epi16(x2, wv[c]));
                    }
                }
            }
        } else {
            const uint8_t * xr[kRowsPure];
            term_rows<kRowsPure>(term, r0, nr, bytes, zeros, xr, p.x_scales, zero_scale, xs);
            for (int64_t k = 0; k < padded; k += 2) {
                const int8_t * wk = wp + k * kCols8;
                __m256i wv[C];
                IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) {
                    wv[c] = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wk + c * 16)));
                }
                IRODORI_AVX2_UNROLL for (int rr = 0; rr < kRowsPure; rr++) {
                    int32_t pair;
                    std::memcpy(&pair, xr[rr] + k * 2, 4);
                    const __m256i x2 = _mm256_set1_epi32(pair);
                    IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) {
                        iv[rr][c] = _mm256_add_epi32(iv[rr][c], _mm256_madd_epi16(x2, wv[c]));
                    }
                }
            }
        }
        IRODORI_AVX2_UNROLL for (int rr = 0; rr < kRowsPure; rr++) {
            if (rr >= nr) break;
            const __m256 scale = _mm256_set1_ps(*xs[rr]);
            float * yr = p.y + (r0 + rr - p.y_from) * p.y_stride + t * kCols8;
            IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) {
                const __m256 base = FirstTap ? bias[c] : load_ps_tail(yr + c * 8, rem[c]);
                store_ps_tail(yr + c * 8, rem[c],
                              _mm256_fmadd_ps(_mm256_cvtepi32_ps(iv[rr][c]), _mm256_mul_ps(cv[c], scale), base));
            }
        }
    }
}

inline void out1_int8_pure(const Product & p, int64_t r_begin, int64_t r_end, const void * zeros, const float * zero_scale) {
    const Packed & w = *p.w;
    const float bias0 = p.bias[0];
    const int64_t ot = tiles8(w.out), padded = blocks(w.in) * kBlock, bytes = padded * 2;
    const size_t flat_size = (size_t) p.n_terms * (size_t) padded;
    alignas(32) int16_t w_stack[8 * 128];
    std::vector<int16_t> w_heap;
    int16_t * w_flat = w_stack;
    if (flat_size > 8 * 128) {
        w_heap.resize(flat_size);
        w_flat = w_heap.data();
    }
    float w_scale[8];
    for (int j = 0; j < p.n_terms; j++) {
        const size_t at = (size_t) (p.terms[j].tap * ot);
        const int8_t * wp = static_cast<const int8_t *>(w.values) + at * (size_t) padded * kCols8;
        int16_t * dst = w_flat + (size_t) j * (size_t) padded;
        for (int64_t k = 0; k < padded; k += 2) {
            dst[k] = wp[k * kCols8];
            dst[k + 1] = wp[k * kCols8 + 1];
        }
        w_scale[j] = w.scales[at * kCols8];
    }
    for (int64_t r = r_begin; r < r_end; r += 8) {
        const int64_t nr = std::min<int64_t>(8, r_end - r);
        __m256 acc = _mm256_set1_ps(bias0);
        for (int j = 0; j < p.n_terms; j++) {
            const Term & term = p.terms[j];
            const int16_t * wf = w_flat + (size_t) j * (size_t) padded;
            __m256i iv[8];
            IRODORI_AVX2_UNROLL for (int rr = 0; rr < 8; rr++) iv[rr] = _mm256_setzero_si256();
            __m256 xsc;
            if (nr == 8 && r >= term.lo && r + 8 <= term.hi) {
                const int64_t first = r + term.offset;
                const int16_t * xb = static_cast<const int16_t *>(term.x) + first * padded;
                xsc = _mm256_loadu_ps(p.x_scales + first);
                for (int64_t k = 0; k < padded; k += 16) {
                    const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wf + k));
                    IRODORI_AVX2_UNROLL for (int rr = 0; rr < 8; rr++) {
                        iv[rr] = _mm256_add_epi32(
                            iv[rr], _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb + rr * padded + k)), wv));
                    }
                }
            } else {
                const uint8_t * xr[8];
                const float * xs[8];
                term_rows<8>(term, r, nr, bytes, zeros, xr, p.x_scales, zero_scale, xs);
                alignas(32) float sv[8];
                IRODORI_AVX2_UNROLL for (int rr = 0; rr < 8; rr++) sv[rr] = *xs[rr];
                xsc = _mm256_load_ps(sv);
                for (int64_t k = 0; k < padded; k += 16) {
                    const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wf + k));
                    IRODORI_AVX2_UNROLL for (int rr = 0; rr < 8; rr++) {
                        iv[rr] = _mm256_add_epi32(
                            iv[rr], _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(xr[rr] + k * 2)), wv));
                    }
                }
            }
            const __m128i lo = hsum4_epi32(iv[0], iv[1], iv[2], iv[3]);
            const __m128i hi = hsum4_epi32(iv[4], iv[5], iv[6], iv[7]);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_set_m128i(hi, lo)),
                                  _mm256_mul_ps(_mm256_set1_ps(w_scale[j]), xsc), acc);
        }
        store_ps_tail(p.y + r - p.y_from, nr, acc);
    }
}

}  // namespace irodori::avx2
