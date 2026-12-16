// Convolutions and linear layers for the AVX2 family (F32, F16, Q8_0, widened BF16, and int8 via Products::int8).

#include <immintrin.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "numeric.h"
#include "products.h"

namespace irodori::avx2 {

thread_local Scratch<uint16_t> t_bf16[2];
thread_local Scratch<uint8_t> t_u8[2];
thread_local Scratch<int16_t> t_i16[2];
thread_local Scratch<float> t_scales[2];
thread_local Scratch<float> t_pre_row;

namespace {

// One tap of a 6x16 F32/F16 product over <= kChunk rows: looping taps outside rows keeps each tap's weight panel
// hot in L1d across all row tiles while keeping the exact same tap summation order.
template <Format F, int C, bool FirstTap>
void tap_f_cols(const Product & p, int j, int64_t r_begin, int64_t r_end, int64_t t, int64_t cols, const void * zeros) {
    const Packed & w = *p.w;
    const int64_t ot = tiles(w.out), row = w.in, bytes = row * 4;
    const Term & term = p.terms[j];
    using W = std::conditional_t<F == Format::F16, uint16_t, float>;
    const W * wp = static_cast<const W *>(w.values) + (term.tap * ot + t) * row * kCols;

    int64_t rem[C];
    IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) rem[c] = std::min<int64_t>(8, cols - c * 8);

    for (int64_t r0 = r_begin; r0 < r_end; r0 += kRows) {
        const int64_t nr = std::min<int64_t>(kRows, r_end - r0);
        __m256 acc[kRows][C];
        if constexpr (FirstTap) {
            IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) {
                const __m256 b = load_ps_tail(p.bias + t * kCols + c * 8, rem[c]);
                IRODORI_AVX2_UNROLL for (int rr = 0; rr < kRows; rr++) acc[rr][c] = b;
            }
        } else {
            IRODORI_AVX2_UNROLL for (int rr = 0; rr < kRows; rr++) {
                if (rr < nr) {
                    const float * yr = p.y + (r0 + rr - p.y_from) * p.y_stride + t * kCols;
                    IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) acc[rr][c] = load_ps_tail(yr + c * 8, rem[c]);
                } else {
                    IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) acc[rr][c] = _mm256_setzero_ps();
                }
            }
        }
        if (nr == kRows && r0 >= term.lo && r0 + kRows <= term.hi) {
            const float * xb = static_cast<const float *>(term.x) + (r0 + term.offset) * row;
            for (int64_t i = 0; i < row; i++) {
                __m256 wv[C];
                IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) {
                    if constexpr (F == Format::F16) {
                        wv[c] = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wp + i * kCols + c * 8)));
                    } else {
                        wv[c] = _mm256_loadu_ps(wp + i * kCols + c * 8);
                    }
                }
                IRODORI_AVX2_UNROLL for (int rr = 0; rr < kRows; rr++) {
                    const __m256 x = _mm256_broadcast_ss(xb + rr * row + i);
                    IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) acc[rr][c] = _mm256_fmadd_ps(x, wv[c], acc[rr][c]);
                }
            }
        } else {
            const uint8_t * xr[kRows];
            term_rows<kRows>(term, r0, nr, bytes, zeros, xr);
            for (int64_t i = 0; i < row; i++) {
                __m256 wv[C];
                IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) {
                    if constexpr (F == Format::F16) {
                        wv[c] = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(wp + i * kCols + c * 8)));
                    } else {
                        wv[c] = _mm256_loadu_ps(wp + i * kCols + c * 8);
                    }
                }
                IRODORI_AVX2_UNROLL for (int rr = 0; rr < kRows; rr++) {
                    const __m256 x = _mm256_broadcast_ss(reinterpret_cast<const float *>(xr[rr]) + i);
                    IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) acc[rr][c] = _mm256_fmadd_ps(x, wv[c], acc[rr][c]);
                }
            }
        }
        IRODORI_AVX2_UNROLL for (int rr = 0; rr < kRows; rr++) {
            if (rr >= nr) break;
            float * yr = p.y + (r0 + rr - p.y_from) * p.y_stride + t * kCols;
            IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) store_ps_tail(yr + c * 8, rem[c], acc[rr][c]);
        }
    }
}

template <Format F>
void run_f_tile(const Product & p, int64_t r_begin, int64_t r_end, int64_t t, const void * zeros) {
    const int64_t cols = std::min<int64_t>(kCols, p.w->out - t * kCols);
    if (p.n_terms <= 0 || r_begin >= r_end) return;
    const int64_t step = p.n_terms > 1 ? kChunk : (r_end - r_begin);
    for (int64_t rb = r_begin; rb < r_end; rb += step) {
        const int64_t re = std::min(r_end, rb + step);
        if (cols > 8) {
            tap_f_cols<F, 2, true>(p, 0, rb, re, t, cols, zeros);
            for (int j = 1; j < p.n_terms; j++) tap_f_cols<F, 2, false>(p, j, rb, re, t, cols, zeros);
        } else {
            tap_f_cols<F, 1, true>(p, 0, rb, re, t, cols, zeros);
            for (int j = 1; j < p.n_terms; j++) tap_f_cols<F, 1, false>(p, j, rb, re, t, cols, zeros);
        }
    }
}

// On-the-fly Q8_0 dequantization in registers, specialized for R rows.
template <int R> void tile_q8(const Product & p, int64_t r0, int64_t nr, int64_t t) {
    const Packed & w = *p.w;
    const int64_t cols = std::min<int64_t>(kCols, w.out - t * kCols), nb = w.in / kQ8Block;
    const int64_t rem0 = std::min<int64_t>(8, cols), rem1 = std::max<int64_t>(0, cols - 8);
    const __m256 b0 = load_ps_tail(p.bias + t * kCols, rem0), b1 = load_ps_tail(p.bias + t * kCols + 8, rem1);
    __m256 acc0[R], acc1[R];
    IRODORI_AVX2_UNROLL for (int rr = 0; rr < R; rr++) {
        acc0[rr] = b0;
        acc1[rr] = b1;
    }
    const float * xbase = static_cast<const float *>(p.terms[0].x);
    const float * xr[R];
    IRODORI_AVX2_UNROLL for (int rr = 0; rr < R; rr++) xr[rr] = xbase + std::min(r0 + rr, p.rows - 1) * w.in;
    const auto * panels = static_cast<const Q8Panel *>(w.values) + t * nb;
    for (int64_t j = 0; j < nb; j++) {
        const Q8Panel & panel = panels[j];
        const __m256 s0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(panel.d)));
        const __m256 s1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(panel.d + 8)));
        const int64_t base = j * kQ8Block;
        for (int64_t i = 0; i < kQ8Block; i++) {
            const __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(panel.q[i]))));
            const __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(panel.q[i] + 8))));
            const __m256 w0 = _mm256_mul_ps(s0, q0);
            const __m256 w1 = _mm256_mul_ps(s1, q1);
            IRODORI_AVX2_UNROLL for (int rr = 0; rr < R; rr++) {
                const __m256 xv = _mm256_broadcast_ss(xr[rr] + base + i);
                acc0[rr] = _mm256_fmadd_ps(xv, w0, acc0[rr]);
                acc1[rr] = _mm256_fmadd_ps(xv, w1, acc1[rr]);
            }
        }
    }
    IRODORI_AVX2_UNROLL for (int rr = 0; rr < R; rr++) {
        if (rr >= nr) break;
        float * yr = p.y + (r0 + rr - p.y_from) * p.y_stride + t * kCols;
        store_ps_tail(yr, rem0, acc0[rr]);
        store_ps_tail(yr + 8, rem1, acc1[rr]);
    }
}

// 5x16 BF16 tap widened to float32 for FMA (high product first, matching vdpbf16ps), spill-free in 16 YMMs.
template <int C, bool FirstTap>
void tap_bf16_cols(const Product & p, int j, int64_t r_begin, int64_t r_end, int64_t t, int64_t cols, const void * zeros) {
    constexpr int64_t kRowsB = 5;
    const Packed & w = *p.w;
    const int64_t ot = tiles(w.out), row = even(w.in), bytes = row * 2;
    const Term & term = p.terms[j];
    const uint16_t * wp = static_cast<const uint16_t *>(w.values) + (term.tap * ot + t) * row * kCols;

    int64_t rem[C];
    IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) rem[c] = std::min<int64_t>(8, cols - c * 8);
    const __m256i hi_mask = _mm256_set1_epi32(-65536);

    for (int64_t r0 = r_begin; r0 < r_end; r0 += kRowsB) {
        const int64_t nr = std::min<int64_t>(kRowsB, r_end - r0);
        __m256 acc[kRowsB][C];
        if constexpr (FirstTap) {
            IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) {
                const __m256 b = load_ps_tail(p.bias + t * kCols + c * 8, rem[c]);
                IRODORI_AVX2_UNROLL for (int rr = 0; rr < kRowsB; rr++) acc[rr][c] = b;
            }
        } else {
            IRODORI_AVX2_UNROLL for (int rr = 0; rr < kRowsB; rr++) {
                if (rr < nr) {
                    const float * yr = p.y + (r0 + rr - p.y_from) * p.y_stride + t * kCols;
                    IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) acc[rr][c] = load_ps_tail(yr + c * 8, rem[c]);
                } else {
                    IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) acc[rr][c] = _mm256_setzero_ps();
                }
            }
        }
        if (nr == kRowsB && r0 >= term.lo && r0 + kRowsB <= term.hi) {
            const uint16_t * xb = static_cast<const uint16_t *>(term.x) + (r0 + term.offset) * row;
            for (int64_t i = 0; i < row; i += 2) {
                __m256 wh[C];
                IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) {
                    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wp + i * kCols + c * 16));
                    wh[c] = _mm256_castsi256_ps(_mm256_and_si256(raw, hi_mask));
                }
                IRODORI_AVX2_UNROLL for (int rr = 0; rr < kRowsB; rr++) {
                    const __m256 x = _mm256_castsi256_ps(_mm256_set1_epi32((int32_t) ((uint32_t) xb[rr * row + i + 1] << 16)));
                    IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) acc[rr][c] = _mm256_fmadd_ps(wh[c], x, acc[rr][c]);
                }
                __m256 wl[C];
                IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) {
                    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wp + i * kCols + c * 16));
                    wl[c] = _mm256_castsi256_ps(_mm256_slli_epi32(raw, 16));
                }
                IRODORI_AVX2_UNROLL for (int rr = 0; rr < kRowsB; rr++) {
                    const __m256 x = _mm256_castsi256_ps(_mm256_set1_epi32((int32_t) ((uint32_t) xb[rr * row + i] << 16)));
                    IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) acc[rr][c] = _mm256_fmadd_ps(wl[c], x, acc[rr][c]);
                }
            }
        } else {
            const uint8_t * xr[kRowsB];
            term_rows<kRowsB>(term, r0, nr, bytes, zeros, xr);
            for (int64_t i = 0; i < row; i += 2) {
                __m256 wh[C];
                IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) {
                    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wp + i * kCols + c * 16));
                    wh[c] = _mm256_castsi256_ps(_mm256_and_si256(raw, hi_mask));
                }
                IRODORI_AVX2_UNROLL for (int rr = 0; rr < kRowsB; rr++) {
                    uint16_t h16;
                    std::memcpy(&h16, xr[rr] + (i + 1) * 2, 2);
                    const __m256 x = _mm256_castsi256_ps(_mm256_set1_epi32((int32_t) ((uint32_t) h16 << 16)));
                    IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) acc[rr][c] = _mm256_fmadd_ps(wh[c], x, acc[rr][c]);
                }
                __m256 wl[C];
                IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) {
                    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wp + i * kCols + c * 16));
                    wl[c] = _mm256_castsi256_ps(_mm256_slli_epi32(raw, 16));
                }
                IRODORI_AVX2_UNROLL for (int rr = 0; rr < kRowsB; rr++) {
                    uint16_t l16;
                    std::memcpy(&l16, xr[rr] + i * 2, 2);
                    const __m256 x = _mm256_castsi256_ps(_mm256_set1_epi32((int32_t) ((uint32_t) l16 << 16)));
                    IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) acc[rr][c] = _mm256_fmadd_ps(wl[c], x, acc[rr][c]);
                }
            }
        }
        IRODORI_AVX2_UNROLL for (int rr = 0; rr < kRowsB; rr++) {
            if (rr >= nr) break;
            float * yr = p.y + (r0 + rr - p.y_from) * p.y_stride + t * kCols;
            IRODORI_AVX2_UNROLL for (int c = 0; c < C; c++) store_ps_tail(yr + c * 8, rem[c], acc[rr][c]);
        }
    }
}

void run_bf16_tile(const Product & p, int64_t r_begin, int64_t r_end, int64_t t, const void * zeros) {
    const int64_t cols = std::min<int64_t>(kCols, p.w->out - t * kCols);
    if (p.n_terms <= 0 || r_begin >= r_end) return;
    const int64_t step = p.n_terms > 1 ? kChunk : (r_end - r_begin);
    for (int64_t rb = r_begin; rb < r_end; rb += step) {
        const int64_t re = std::min(r_end, rb + step);
        if (cols > 8) {
            tap_bf16_cols<2, true>(p, 0, rb, re, t, cols, zeros);
            for (int j = 1; j < p.n_terms; j++) tap_bf16_cols<2, false>(p, j, rb, re, t, cols, zeros);
        } else {
            tap_bf16_cols<1, true>(p, 0, rb, re, t, cols, zeros);
            for (int j = 1; j < p.n_terms; j++) tap_bf16_cols<1, false>(p, j, rb, re, t, cols, zeros);
        }
    }
}

void out1_bf16(const Product & p, int64_t r_begin, int64_t r_end, const void * zeros) {
    const Packed & w = *p.w;
    const float bias0 = p.bias[0];
    const int64_t ot = tiles(w.out), in2 = even(w.in), padded = (in2 + 15) / 16 * 16;
    std::vector<uint16_t> w_flat((size_t) p.n_terms * (size_t) padded, 0);
    for (int j = 0; j < p.n_terms; j++) {
        const uint16_t * wp = static_cast<const uint16_t *>(w.values) + (p.terms[j].tap * ot) * in2 * kCols;
        uint16_t * dst = w_flat.data() + (size_t) j * (size_t) padded;
        for (int64_t i = 0; i < in2; i += 2) {
            dst[i] = wp[i * kCols];
            dst[i + 1] = wp[i * kCols + 1];
        }
    }
    const int64_t bytes = row_bytes(w);
    for (int64_t r = r_begin; r < r_end; r += 4) {
        const int64_t nr = std::min<int64_t>(4, r_end - r);
        __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
        for (int j = 0; j < p.n_terms; j++) {
            const uint8_t * xr[4];
            term_rows<4>(p.terms[j], r, nr, bytes, zeros, xr);
            const uint16_t * wf = w_flat.data() + (size_t) j * (size_t) padded;
            int64_t i = 0;
            for (; i + 16 <= in2; i += 16) {
                const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wf + i));
                IRODORI_AVX2_UNROLL for (int rr = 0; rr < 4; rr++) {
                    acc[rr] = dot_bf16(acc[rr], wv, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xr[rr] + i * 2)));
                }
            }
            if (i < in2) {
                const __m256i m = lanes8((in2 - i) / 2);
                const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wf + i));
                IRODORI_AVX2_UNROLL for (int rr = 0; rr < 4; rr++) {
                    const __m256i xv = _mm256_maskload_epi32(reinterpret_cast<const int *>(xr[rr] + i * 2), m);
                    acc[rr] = dot_bf16(acc[rr], wv, xv);
                }
            }
        }
        for (int64_t rr = 0; rr < nr; rr++) p.y[r + rr - p.y_from] = bias0 + hsum_ps(acc[rr]);
    }
}

void convolve(const Products & products, const float * x, int64_t t, const Packed & w, const float * bias, int64_t dilation,
              float * y, const Snake * pre) {
    const Input in(w, x, t, products.vnni, pre);
    products.run({convolution(in, t, w, bias, dilation, y)});
}

void convolve_transposed(const Products & products, const float * x, int64_t t, const Packed & w, const float * bias,
                         int64_t stride, float * y, const Snake * pre) {
    const Input in(w, x, t, products.vnni, pre);
    const int64_t half = stride / 2;
    std::vector<Product> ps;
    for (int64_t j = 0; j < stride; j++) {
        Product p{y + j * w.out, stride * w.out, t, &w, bias, in.scales, {}, 2};
        p.terms[0] = {in.x, 0, 0, t, j + half};
        p.terms[1] = j < half ? Term{in.x, -1, 1, t, j + half + stride} : Term{in.x, 1, 0, t - 1, j - half};
        // The two scaled integer sums must reach the FMA in tap order, as in the plain convolution.
        if (w.format == Format::Int8 && j >= half) std::swap(p.terms[0], p.terms[1]);
        ps.push_back(p);
    }
    products.run(ps);
}

}  // namespace

void Products::run_rows(const Product & p, int64_t r_begin, int64_t r_end, int64_t t_begin, int64_t t_end, const void * zeros,
                        const float * zero_scale) const {
    const Format f = p.w->format;
    if (f == Format::Int8) return int8(p, r_begin, r_end, t_begin, t_end, zeros, zero_scale);
    if (f == Format::BF16) {
        if (p.w->out == 1 && p.y_stride == 1 && t_begin == 0 && t_end == 1) return out1_bf16(p, r_begin, r_end, zeros);
        for (int64_t t = t_begin; t < t_end; t++) run_bf16_tile(p, r_begin, r_end, t, zeros);
        return;
    }
    if (p.w->out == 1 && p.y_stride == 1 && t_begin == 0 && t_end == 1) {
        run_rows_out1(p, r_begin, r_end, zeros);
        return;
    }
    if (f == Format::Q8_0) {
        for (int64_t t = t_begin; t < t_end; t++) {
            for (int64_t r = r_begin; r < r_end; r += kRows) {
                const int64_t nr = std::min(kRows, r_end - r);
                if (nr == 1) tile_q8<1>(p, r, 1, t);
                else if (nr <= 3) tile_q8<3>(p, r, nr, t);
                else tile_q8<kRows>(p, r, nr, t);
            }
        }
        return;
    }
    for (int64_t t = t_begin; t < t_end; t++) {
        if (f == Format::F16) run_f_tile<Format::F16>(p, r_begin, r_end, t, zeros);
        else run_f_tile<Format::F32>(p, r_begin, r_end, t, zeros);
    }
}

void Products::run(const std::vector<Product> & ps) const {
    struct Job {
        const Product * p;
        int64_t r_begin, r_end, t_begin, t_end;
    };
    int64_t chunks = 0, bytes = 0, total_ot = 0;
    bool all_linear_short = !ps.empty();
    for (const Product & p : ps) {
        chunks += (p.rows + kChunk - 1) / kChunk;
        bytes = std::max(bytes, row_bytes(*p.w));
        total_ot += output_tiles(*p.w);
        if (p.n_terms != 1 || p.rows > 512) all_linear_short = false;
    }
    const int64_t want = 8 * (int64_t) threads();
    std::vector<Job> jobs;
    if (all_linear_short && total_ot >= 2 * (int64_t) threads()) {
        for (const Product & p : ps) {
            const int64_t ot = output_tiles(*p.w);
            const int64_t groups = std::max<int64_t>(1, std::min<int64_t>(ot, (want * ot + total_ot - 1) / total_ot));
            for (int64_t g = 0; g < groups; g++) {
                const int64_t t0 = g * ot / groups, t1 = (g + 1) * ot / groups;
                if (t0 < t1) jobs.push_back({&p, 0, p.rows, t0, t1});
            }
        }
    } else {
        for (const Product & p : ps) {
            const int64_t ot = output_tiles(*p.w);
            const int64_t groups = std::max<int64_t>(1, std::min<int64_t>(ot, (want + chunks - 1) / std::max<int64_t>(chunks, 1)));
            const int64_t per = (ot + groups - 1) / groups;
            for (int64_t r = 0; r < p.rows; r += kChunk) {
                for (int64_t t = 0; t < ot; t += per) {
                    jobs.push_back({&p, r, std::min(p.rows, r + kChunk), t, std::min(ot, t + per)});
                }
            }
        }
    }
    const std::vector<uint8_t> zeros((size_t) bytes, 0);
    const float zero_scale = 0.0f;
    parallel_for((int64_t) jobs.size(), [&](int64_t j) {
        const Job & job = jobs[(size_t) j];
        run_rows(*job.p, job.r_begin, job.r_end, job.t_begin, job.t_end, zeros.data(), &zero_scale);
    });
}

Product convolution(const Input & in, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y) {
    if (w.k < 1) throw std::logic_error("a convolution needs at least one tap");
    if (w.k > 8) throw std::logic_error("convolutions wider than 8 taps are not written");
    Product p{y, w.out, t, &w, bias, in.scales, {}, (int) w.k};
    const int64_t pad = (w.k - 1) * dilation / 2;
    for (int64_t tap = 0; tap < w.k; tap++) {
        const int64_t offset = tap * dilation - pad;
        p.terms[tap] = {in.x, offset, std::max<int64_t>(0, -offset), std::min<int64_t>(t, t - offset), tap};
    }
    return p;
}

void release_products_scratch() {
    for (auto & a : t_bf16) a = {};
    for (auto & a : t_u8) a = {};
    for (auto & a : t_i16) a = {};
    for (auto & a : t_scales) a = {};
    t_pre_row = {};
}

void Products::conv1d(const float * x, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y) const {
    convolve(*this, x, t, w, bias, dilation, y, nullptr);
}

void Products::linear_group(const float * x, int64_t t, const LinearOut * outs, int n, const RmsModulate * mod, float * work) const {
    if (n <= 0) return;
    const float * src = x;
    const RmsModulate * fused_mod = nullptr;
    std::vector<float> tmp;
    if (mod) {
        if (rounds_input(*outs[0].w)) {
            fused_mod = mod;
        } else {
            const int64_t in = outs[0].w->in;
            if (!work) {
                tmp.resize((size_t) (t * in));
                work = tmp.data();
            }
            rms_norm_modulate(x, t, in, mod->eps, mod->shift, mod->scale, work);
            src = work;
        }
    }
    const Input in(*outs[0].w, src, t, vnni, nullptr, fused_mod);
    std::vector<Product> ps;
    ps.reserve((size_t) n);
    for (int i = 0; i < n; i++) {
        if (outs[i].w->k != 1 || outs[i].w->in != outs[0].w->in || outs[i].w->format != outs[0].w->format) {
            throw std::logic_error("linear_group outputs must be linear layers of the same input width and format");
        }
        ps.push_back(convolution(in, t, *outs[i].w, outs[i].bias, 1, outs[i].y));
    }
    run(ps);
}

void Products::conv_transpose(const float * x, int64_t t, const Packed & w, const float * bias, int64_t stride, float * y) const {
    convolve_transposed(*this, x, t, w, bias, stride, y, nullptr);
}

void Products::snake_conv1d(const float * x, int64_t t, const Snake & s, float * work, const Packed & w, const float * bias,
                            int64_t dilation, float * y) const {
    if (rounds_input(w)) return convolve(*this, x, t, w, bias, dilation, y, &s);
    snake(x, work, t, w.in, s.alpha, s.inv_alpha);
    convolve(*this, work, t, w, bias, dilation, y, nullptr);
}

void Products::snake_conv_transpose(const float * x, int64_t t, const Snake & s, float * work, const Packed & w,
                                    const float * bias, int64_t stride, float * y) const {
    if (rounds_input(w)) return convolve_transposed(*this, x, t, w, bias, stride, y, &s);
    snake(x, work, t, w.in, s.alpha, s.inv_alpha);
    convolve_transposed(*this, work, t, w, bias, stride, y, nullptr);
}

}  // namespace irodori::avx2
