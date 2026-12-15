// The SSE4.1 matrix products: 5x8 tiles of F32, F16 (branchless SSE4.1 widening) and int8 (pmovsxbw + pmaddwd + paddd)
// that convolutions, linear layers and the codec's fused residual unit run on.

#include <smmintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "numeric.h"
#include "parallel.h"
#include "sse41.h"

namespace irodori {
namespace sse41 {

namespace {

template <typename T> class Scratch {
public:
    T * get(int64_t n) {
        if (n > size_) {
            data_.reset(new T[(size_t) n]);
            size_ = n;
        }
        return data_.get();
    }

private:
    std::unique_ptr<T[]> data_;
    int64_t size_ = 0;
};

thread_local Scratch<int16_t> t_i16[2];
thread_local Scratch<float> t_scales[2];
thread_local Scratch<float> t_pre_row;
thread_local Scratch<float> t_f16_panel;

bool rounds_input(const Packed & w) { return w.format == Format::Int8; }

int64_t row_bytes(const Packed & w) {
    switch (w.format) {
        case Format::F32: return w.in * 4;
        case Format::F16: return w.in * 4;
        case Format::BF16: throw std::logic_error("BF16 is not supported by the SSE4.1 kernels");
        case Format::Int8: return blocks(w.in) * kBlock * 2;
    }
    return 0;
}

struct Input {
    int16_t * q = nullptr;
    float * scales = nullptr;
    const void * x = nullptr;
    int64_t row = 0;

    Input(const Packed & w, int64_t t, int set) {
        row = blocks(w.in) * kBlock;
        q = t_i16[set].get(t * row);
        scales = t_scales[set].get(t);
        x = q;
    }

    Input(const Packed & w, const float * x_in, int64_t t, const Snake * pre = nullptr, const RmsModulate * mod = nullptr)
        : x(x_in) {
        if (!rounds_input(w)) return;
        *this = Input(w, t, 0);
        const int64_t in = w.in;
        const int64_t chunk = std::max<int64_t>(1, std::min<int64_t>(kChunk, (t + 4 * threads() - 1) / (4 * threads())));
        parallel_for((t + chunk - 1) / chunk, [&](int64_t c) {
            float * tmp = (pre || mod) ? t_pre_row.get(in) : nullptr;
            for (int64_t r = c * chunk; r < std::min(t, (c + 1) * chunk); r++) {
                int16_t * dst = q + r * row;
                if (mod) {
                    round_modulated_row(w, x_in + r * in, *mod, tmp, dst, scales + r);
                } else if (pre) {
                    snake_round_row(w, x_in + r * in, *pre, tmp, dst, scales + r);
                } else {
                    round_row(w, x_in + r * in, dst, scales + r);
                }
            }
        });
    }
};

// One tap of a 5x8 F32 product over <= kChunk rows (F16 panels are widened once per tap into L1/L2 scratch before
// the row loop, eliminating 48x repeated software F16->F32 conversions and pblendvb register pressure).
template <int C, bool FirstTap>
void tap_f_cols(const Product & p, int j, int64_t r_begin, int64_t r_end, int64_t t, int64_t cols, const float * wp,
                const void * zeros) {
    const Packed & w = *p.w;
    const int64_t row = w.in, bytes = row * 4;
    const Term & term = p.terms[j];

    int64_t rem[C];
    IRODORI_SSE41_UNROLL for (int c = 0; c < C; c++) rem[c] = std::min<int64_t>(4, cols - c * 4);

    for (int64_t r0 = r_begin; r0 < r_end; r0 += kRows) {
        const int64_t nr = std::min<int64_t>(kRows, r_end - r0);
        __m128 acc[kRows][C];
        if constexpr (FirstTap) {
            IRODORI_SSE41_UNROLL for (int c = 0; c < C; c++) {
                const __m128 b = load_ps_tail(p.bias + t * kCols + c * 4, rem[c]);
                IRODORI_SSE41_UNROLL for (int rr = 0; rr < kRows; rr++) acc[rr][c] = b;
            }
        } else {
            IRODORI_SSE41_UNROLL for (int rr = 0; rr < kRows; rr++) {
                if (rr < nr) {
                    const float * yr = p.y + (r0 + rr - p.y_from) * p.y_stride + t * kCols;
                    IRODORI_SSE41_UNROLL for (int c = 0; c < C; c++) acc[rr][c] = load_ps_tail(yr + c * 4, rem[c]);
                } else {
                    IRODORI_SSE41_UNROLL for (int c = 0; c < C; c++) acc[rr][c] = _mm_setzero_ps();
                }
            }
        }
        if (nr == kRows && r0 >= term.lo && r0 + kRows <= term.hi) {
            const float * xb = static_cast<const float *>(term.x) + (r0 + term.offset) * row;
            for (int64_t i = 0; i < row; i++) {
                __m128 wv[C];
                IRODORI_SSE41_UNROLL for (int c = 0; c < C; c++) wv[c] = _mm_loadu_ps(wp + i * kCols + c * 4);
                IRODORI_SSE41_UNROLL for (int rr = 0; rr < kRows; rr++) {
                    const __m128 b = _mm_set1_ps(xb[rr * row + i]);
                    IRODORI_SSE41_UNROLL for (int c = 0; c < C; c++) acc[rr][c] = _mm_add_ps(acc[rr][c], _mm_mul_ps(b, wv[c]));
                }
            }
        } else {
            const uint8_t * xr[kRows];
            term_rows<kRows>(term, r0, nr, bytes, zeros, xr);
            for (int64_t i = 0; i < row; i++) {
                __m128 wv[C];
                IRODORI_SSE41_UNROLL for (int c = 0; c < C; c++) wv[c] = _mm_loadu_ps(wp + i * kCols + c * 4);
                IRODORI_SSE41_UNROLL for (int rr = 0; rr < kRows; rr++) {
                    const __m128 b = _mm_set1_ps(reinterpret_cast<const float *>(xr[rr])[i]);
                    IRODORI_SSE41_UNROLL for (int c = 0; c < C; c++) acc[rr][c] = _mm_add_ps(acc[rr][c], _mm_mul_ps(b, wv[c]));
                }
            }
        }
        IRODORI_SSE41_UNROLL for (int rr = 0; rr < kRows; rr++) {
            if (rr >= nr) break;
            float * yr = p.y + (r0 + rr - p.y_from) * p.y_stride + t * kCols;
            IRODORI_SSE41_UNROLL for (int c = 0; c < C; c++) store_ps_tail(yr + c * 4, rem[c], acc[rr][c]);
        }
    }
}

template <Format F>
const float * panel_f32(const Packed & w, int64_t tap, int64_t t) {
    const int64_t ot = tiles(w.out), elems = w.in * kCols;
    if constexpr (F == Format::F32) {
        return static_cast<const float *>(w.values) + (tap * ot + t) * elems;
    } else {
        const uint16_t * src = static_cast<const uint16_t *>(w.values) + (tap * ot + t) * elems;
        float * dst = t_f16_panel.get(elems);
        for (int64_t i = 0; i < elems; i += 8) {
            _mm_storeu_ps(dst + i, cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(src + i))));
            _mm_storeu_ps(dst + i + 4, cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(src + i + 4))));
        }
        return dst;
    }
}

template <Format F>
void run_f_tile(const Product & p, int64_t r_begin, int64_t r_end, int64_t t, const void * zeros) {
    const int64_t cols = std::min<int64_t>(kCols, p.w->out - t * kCols);
    if (p.n_terms <= 0 || r_begin >= r_end) return;
    const int64_t step = p.n_terms > 1 ? kChunk : (r_end - r_begin);
    for (int64_t rb = r_begin; rb < r_end; rb += step) {
        const int64_t re = std::min(r_end, rb + step);
        const float * wp0 = panel_f32<F>(*p.w, p.terms[0].tap, t);
        if (cols > 4) {
            tap_f_cols<2, true>(p, 0, rb, re, t, cols, wp0, zeros);
            for (int j = 1; j < p.n_terms; j++) {
                tap_f_cols<2, false>(p, j, rb, re, t, cols, panel_f32<F>(*p.w, p.terms[j].tap, t), zeros);
            }
        } else {
            tap_f_cols<1, true>(p, 0, rb, re, t, cols, wp0, zeros);
            for (int j = 1; j < p.n_terms; j++) {
                tap_f_cols<1, false>(p, j, rb, re, t, cols, panel_f32<F>(*p.w, p.terms[j].tap, t), zeros);
            }
        }
    }
}

// One tap of a 5x8 SSE4.1 int8 product: paired int8 weights sign-extended via pmovsxbw and accumulated with pmaddwd + paddd.
template <int C, bool FirstTap>
void tap_int8_cols(const Product & p, int j, int64_t r_begin, int64_t r_end, int64_t t, int64_t cols,
                   const void * zeros, const float * zero_scale) {
    const Packed & w = *p.w;
    const int64_t ot = tiles8(w.out), padded = blocks(w.in) * kBlock;
    const int64_t bytes = padded * 2;
    const Term & term = p.terms[j];
    const size_t at = (size_t) (term.tap * ot + t);
    const int8_t * wp = static_cast<const int8_t *>(w.values) + at * (size_t) padded * kCols8;

    int64_t rem[C];
    IRODORI_SSE41_UNROLL for (int c = 0; c < C; c++) rem[c] = std::min<int64_t>(4, cols - c * 4);

    for (int64_t r0 = r_begin; r0 < r_end; r0 += kRows8) {
        const int64_t nr = std::min<int64_t>(kRows8, r_end - r0);
        __m128i iv[kRows8][C];
        IRODORI_SSE41_UNROLL for (int rr = 0; rr < kRows8; rr++) {
            IRODORI_SSE41_UNROLL for (int c = 0; c < C; c++) iv[rr][c] = _mm_setzero_si128();
        }
        const float * xs[kRows8];
        if (nr == kRows8 && r0 >= term.lo && r0 + kRows8 <= term.hi) {
            const int64_t first = r0 + term.offset;
            const int16_t * xb = static_cast<const int16_t *>(term.x) + first * padded;
            IRODORI_SSE41_UNROLL for (int rr = 0; rr < kRows8; rr++) xs[rr] = p.x_scales + first + rr;
            for (int64_t k = 0; k < padded; k += 2) {
                const int8_t * wk = wp + k * kCols8;
                __m128i wv[C];
                IRODORI_SSE41_UNROLL for (int c = 0; c < C; c++) {
                    wv[c] = _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(wk + c * 8)));
                }
                IRODORI_SSE41_UNROLL for (int rr = 0; rr < kRows8; rr++) {
                    int32_t pair;
                    std::memcpy(&pair, xb + rr * padded + k, 4);
                    const __m128i x2 = _mm_set1_epi32(pair);
                    IRODORI_SSE41_UNROLL for (int c = 0; c < C; c++) {
                        iv[rr][c] = _mm_add_epi32(iv[rr][c], _mm_madd_epi16(x2, wv[c]));
                    }
                }
            }
        } else {
            const uint8_t * xr[kRows8];
            term_rows<kRows8>(term, r0, nr, bytes, zeros, xr, p.x_scales, zero_scale, xs);
            for (int64_t k = 0; k < padded; k += 2) {
                const int8_t * wk = wp + k * kCols8;
                __m128i wv[C];
                IRODORI_SSE41_UNROLL for (int c = 0; c < C; c++) {
                    wv[c] = _mm_cvtepi8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(wk + c * 8)));
                }
                IRODORI_SSE41_UNROLL for (int rr = 0; rr < kRows8; rr++) {
                    int32_t pair;
                    std::memcpy(&pair, xr[rr] + k * 2, 4);
                    const __m128i x2 = _mm_set1_epi32(pair);
                    IRODORI_SSE41_UNROLL for (int c = 0; c < C; c++) {
                        iv[rr][c] = _mm_add_epi32(iv[rr][c], _mm_madd_epi16(x2, wv[c]));
                    }
                }
            }
        }
        __m128 bias[C], cv[C];
        IRODORI_SSE41_UNROLL for (int c = 0; c < C; c++) {
            if constexpr (FirstTap) bias[c] = load_ps_tail(p.bias + t * kCols8 + c * 4, rem[c]);
            cv[c] = _mm_loadu_ps(w.scales.data() + at * kCols8 + c * 4);
        }
        IRODORI_SSE41_UNROLL for (int rr = 0; rr < kRows8; rr++) {
            if (rr >= nr) break;
            const __m128 scale = _mm_set1_ps(*xs[rr]);
            float * yr = p.y + (r0 + rr - p.y_from) * p.y_stride + t * kCols8;
            IRODORI_SSE41_UNROLL for (int c = 0; c < C; c++) {
                const __m128 base = FirstTap ? bias[c] : load_ps_tail(yr + c * 4, rem[c]);
                store_ps_tail(yr + c * 4, rem[c], _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(iv[rr][c]), _mm_mul_ps(cv[c], scale)), base));
            }
        }
    }
}

void run_int8_tile(const Product & p, int64_t r_begin, int64_t r_end, int64_t t, const void * zeros, const float * zero_scale) {
    const int64_t cols = std::min<int64_t>(kCols8, p.w->out - t * kCols8);
    if (p.n_terms <= 0 || r_begin >= r_end) return;
    const int64_t step = p.n_terms > 1 ? kChunk : (r_end - r_begin);
    for (int64_t rb = r_begin; rb < r_end; rb += step) {
        const int64_t re = std::min(r_end, rb + step);
        if (cols > 4) {
            tap_int8_cols<2, true>(p, 0, rb, re, t, cols, zeros, zero_scale);
            for (int j = 1; j < p.n_terms; j++) tap_int8_cols<2, false>(p, j, rb, re, t, cols, zeros, zero_scale);
        } else {
            tap_int8_cols<1, true>(p, 0, rb, re, t, cols, zeros, zero_scale);
            for (int j = 1; j < p.n_terms; j++) tap_int8_cols<1, false>(p, j, rb, re, t, cols, zeros, zero_scale);
        }
    }
}

int64_t output_tiles(const Packed & w) { return w.format == Format::Int8 ? tiles8(w.out) : tiles(w.out); }

inline __m128i hsum4_epi32(__m128i a, __m128i b, __m128i c, __m128i d) {
    return _mm_hadd_epi32(_mm_hadd_epi32(a, b), _mm_hadd_epi32(c, d));
}

inline __m128 hsum4_ps(__m128 a, __m128 b, __m128 c, __m128 d) {
    return _mm_hadd_ps(_mm_hadd_ps(a, b), _mm_hadd_ps(c, d));
}

void run_rows_out1(const Product & p, int64_t r_begin, int64_t r_end, const void * zeros, const float * zero_scale) {
    const Packed & w = *p.w;
    const Format f = w.format;
    const float bias0 = p.bias[0];
    if (f == Format::Int8) {
        const int64_t ot = tiles8(w.out), padded = blocks(w.in) * kBlock;
        const int64_t bytes = padded * 2;
        const size_t flat_size = (size_t) p.n_terms * (size_t) padded;
        alignas(16) int16_t w_stack[8 * 128];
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
        for (int64_t r = r_begin; r < r_end; r += 4) {
            const int64_t nr = std::min<int64_t>(4, r_end - r);
            __m128 acc = _mm_set1_ps(bias0);
            for (int j = 0; j < p.n_terms; j++) {
                const Term & term = p.terms[j];
                const int16_t * wf = w_flat + (size_t) j * (size_t) padded;
                __m128i iv[4] = {_mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128()};
                __m128 xsc;
                if (nr == 4 && r >= term.lo && r + 4 <= term.hi) {
                    const int64_t first = r + term.offset;
                    const int16_t * xb = static_cast<const int16_t *>(term.x) + first * padded;
                    xsc = _mm_loadu_ps(p.x_scales + first);
                    for (int64_t k = 0; k < padded; k += 8) {
                        const __m128i wv = _mm_loadu_si128(reinterpret_cast<const __m128i *>(wf + k));
                        IRODORI_SSE41_UNROLL for (int rr = 0; rr < 4; rr++) {
                            const __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xb + rr * padded + k));
                            iv[rr] = _mm_add_epi32(iv[rr], _mm_madd_epi16(xv, wv));
                        }
                    }
                } else {
                    const uint8_t * xr[4];
                    const float * xs[4];
                    term_rows<4>(term, r, nr, bytes, zeros, xr, p.x_scales, zero_scale, xs);
                    alignas(16) float sv[4];
                    IRODORI_SSE41_UNROLL for (int rr = 0; rr < 4; rr++) sv[rr] = *xs[rr];
                    xsc = _mm_load_ps(sv);
                    for (int64_t k = 0; k < padded; k += 8) {
                        const __m128i wv = _mm_loadu_si128(reinterpret_cast<const __m128i *>(wf + k));
                        IRODORI_SSE41_UNROLL for (int rr = 0; rr < 4; rr++) {
                            const __m128i xv = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xr[rr] + k * 2));
                            iv[rr] = _mm_add_epi32(iv[rr], _mm_madd_epi16(xv, wv));
                        }
                    }
                }
                const __m128i sums = hsum4_epi32(iv[0], iv[1], iv[2], iv[3]);
                acc = _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(sums), _mm_mul_ps(_mm_set1_ps(w_scale[j]), xsc)), acc);
            }
            store_ps_tail(p.y + r - p.y_from, nr, acc);
        }
        return;
    }
    const int64_t ot = tiles(w.out), padded = (w.in + 3) / 4 * 4;
    const size_t flat_size = (size_t) p.n_terms * (size_t) padded;
    alignas(16) float w_stack[8 * 128];
    std::vector<float> w_heap;
    float * w_flat = w_stack;
    if (flat_size > 8 * 128) {
        w_heap.resize(flat_size);
        w_flat = w_heap.data();
    }
    std::memset(w_flat, 0, flat_size * sizeof(float));
    for (int j = 0; j < p.n_terms; j++) {
        float * dst = w_flat + (size_t) j * (size_t) padded;
        if (f == Format::F16) {
            const uint16_t * wp = static_cast<const uint16_t *>(w.values) + (p.terms[j].tap * ot) * w.in * kCols;
            for (int64_t i = 0; i < w.in; i++) dst[i] = f16_to_f32(wp[i * kCols]);
        } else {
            const float * wp = static_cast<const float *>(w.values) + (p.terms[j].tap * ot) * w.in * kCols;
            for (int64_t i = 0; i < w.in; i++) dst[i] = wp[i * kCols];
        }
    }
    const int64_t bytes = row_bytes(w);
    for (int64_t r = r_begin; r < r_end; r += 4) {
        const int64_t nr = std::min<int64_t>(4, r_end - r);
        __m128 acc[4] = {_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()};
        for (int j = 0; j < p.n_terms; j++) {
            const uint8_t * xr[4];
            term_rows<4>(p.terms[j], r, nr, bytes, zeros, xr);
            const float * wf = w_flat + (size_t) j * (size_t) padded;
            for (int64_t i = 0; i < w.in; i += 4) {
                const int64_t rem = w.in - i;
                const __m128 wv = _mm_loadu_ps(wf + i);
                IRODORI_SSE41_UNROLL for (int rr = 0; rr < 4; rr++) {
                    acc[rr] = _mm_add_ps(acc[rr], _mm_mul_ps(wv, load_ps_tail(reinterpret_cast<const float *>(xr[rr]) + i, rem)));
                }
            }
        }
        store_ps_tail(p.y + r - p.y_from, nr, _mm_add_ps(_mm_set1_ps(bias0), hsum4_ps(acc[0], acc[1], acc[2], acc[3])));
    }
}

void run_rows(const Product & p, int64_t r_begin, int64_t r_end, int64_t t_begin, int64_t t_end, const void * zeros,
              const float * zero_scale) {
    if (p.w->out == 1 && p.y_stride == 1 && t_begin == 0 && t_end == 1) {
        run_rows_out1(p, r_begin, r_end, zeros, zero_scale);
        return;
    }
    const Format f = p.w->format;
    if (f == Format::Int8) {
        for (int64_t t = t_begin; t < t_end; t++) run_int8_tile(p, r_begin, r_end, t, zeros, zero_scale);
        return;
    }
    if (f == Format::F16) {
        for (int64_t t = t_begin; t < t_end; t++) run_f_tile<Format::F16>(p, r_begin, r_end, t, zeros);
    } else {
        for (int64_t t = t_begin; t < t_end; t++) run_f_tile<Format::F32>(p, r_begin, r_end, t, zeros);
    }
}

void run(const std::vector<Product> & ps) {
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
                for (int64_t t = 0; t < ot; t += per) jobs.push_back({&p, r, std::min(p.rows, r + kChunk), t, std::min(ot, t + per)});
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

void convolve(const float * x, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y, const Snake * pre) {
    const Input in(w, x, t, pre);
    run({convolution(in, t, w, bias, dilation, y)});
}

thread_local Scratch<float> t_unit_h, t_unit_x, t_unit_a, t_unit_scales;
thread_local Scratch<int16_t> t_unit_i16;

void unit(const float * x, float * out, int64_t t, const ResidualUnit & u, const Input & in,
          const ResidualUnit * next, const Input & after) {
    const Packed & w1 = *u.conv1, & w2 = *u.conv2;
    if (w2.k != 1 || w2.in != w1.out || w2.out != w1.in) {
        throw std::logic_error("a residual unit's conv2 is not a linear layer back to its input");
    }
    const Product p1 = convolution(in, t, w1, u.bias1, u.dilation, nullptr);
    const int64_t c = w1.in, mid = w1.out, padded_mid = blocks(mid) * kBlock;
    const std::vector<uint8_t> zeros((size_t) std::max(row_bytes(w1), row_bytes(w2)), 0);
    const float zero_scale = 0.0f;
    parallel_for((t + kChunk - 1) / kChunk, [&](int64_t chunk) {
        const int64_t r0 = chunk * kChunk, n = std::min(kChunk, t - r0);
        Product q1 = p1;
        if (!rounds_input(w1)) {
            const int64_t lo = std::max<int64_t>(0, r0 + q1.terms[0].offset);
            const int64_t hi = std::min(t, r0 + n + q1.terms[q1.n_terms - 1].offset);
            float * local = t_unit_x.get((hi - lo) * c);
            for (int64_t r = lo; r < hi; r++) snake_row(x + r * c, local + (r - lo) * c, c, u.snake1);
            for (int j = 0; j < q1.n_terms; j++) {
                q1.terms[j].x = local;
                q1.terms[j].offset -= lo;
            }
        }
        q1.y = t_unit_h.get(kChunk * mid);
        q1.y_from = r0;
        run_rows(q1, r0, r0 + n, 0, output_tiles(w1), zeros.data(), &zero_scale);

        int16_t * q2_buf = rounds_input(w2) ? t_unit_i16.get(kChunk * padded_mid) : nullptr;
        float * scales = rounds_input(w2) ? t_unit_scales.get(kChunk) : nullptr;
        float * snaked = t_unit_x.get(rounds_input(w2) ? std::max(mid, c) : kChunk * std::max(mid, c));
        if (rounds_input(w2)) {
            for (int64_t i = 0; i < n; i++) {
                snake_round_row(w2, q1.y + i * mid, u.snake2, snaked, q2_buf + i * padded_mid, scales + i);
            }
        } else {
            for (int64_t i = 0; i < n; i++) snake_row(q1.y + i * mid, snaked + i * mid, mid, u.snake2);
        }
        const void * x2 = q2_buf ? (const void *) q2_buf : (const void *) snaked;
        float * a = t_unit_a.get(kChunk * c);
        Product q2{a, c, n, &w2, u.bias2, scales, {{x2, 0, 0, n, 0}}, 1};
        run_rows(q2, 0, n, 0, output_tiles(w2), zeros.data(), &zero_scale);
        const float * xr = x + r0 * c;
        float * yr = out + r0 * c;
        if (!next) {
            const int64_t total = n * c;
            int64_t i = 0;
            for (; i + 4 <= total; i += 4) _mm_storeu_ps(yr + i, _mm_add_ps(_mm_loadu_ps(xr + i), _mm_loadu_ps(a + i)));
            if (i < total) store_ps_tail(yr + i, total - i, _mm_add_ps(load_ps_tail(xr + i, total - i), load_ps_tail(a + i, total - i)));
            return;
        }
        for (int64_t i = 0; i < n; i++) {
            add_snake_round_row(*next->conv1, xr + i * c, a + i * c, yr + i * c, next->snake1, snaked,
                                after.q + (r0 + i) * after.row, after.scales + r0 + i);
        }
    });
}

void convolve_transposed(const float * x, int64_t t, const Packed & w, const float * bias, int64_t stride, float * y,
                         const Snake * pre) {
    const Input in(w, x, t, pre);
    const int64_t half = stride / 2;
    std::vector<Product> ps;
    for (int64_t j = 0; j < stride; j++) {
        Product p{y + j * w.out, stride * w.out, t, &w, bias, in.scales, {}, 2};
        p.terms[0] = {in.x, 0, 0, t, j + half};
        p.terms[1] = j < half ? Term{in.x, -1, 1, t, j + half + stride} : Term{in.x, 1, 0, t - 1, j - half};
        ps.push_back(p);
    }
    run(ps);
}

}  // namespace

void conv1d(const float * x, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y) {
    convolve(x, t, w, bias, dilation, y, nullptr);
}

void linear_group(const float * x, int64_t t, const LinearOut * outs, int n, const RmsModulate * mod, float * work) {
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
    const Input in(*outs[0].w, src, t, nullptr, fused_mod);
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

void conv_transpose(const float * x, int64_t t, const Packed & w, const float * bias, int64_t stride, float * y) {
    convolve_transposed(x, t, w, bias, stride, y, nullptr);
}

void snake_conv1d(const float * x, int64_t t, const Snake & s, float * work, const Packed & w, const float * bias,
                  int64_t dilation, float * y) {
    if (rounds_input(w)) return convolve(x, t, w, bias, dilation, y, &s);
    snake(x, work, t, w.in, s.alpha, s.inv_alpha);
    convolve(work, t, w, bias, dilation, y, nullptr);
}

void snake_conv_transpose(const float * x, int64_t t, const Snake & s, float * work, const Packed & w, const float * bias,
                          int64_t stride, float * y) {
    if (rounds_input(w)) return convolve_transposed(x, t, w, bias, stride, y, &s);
    snake(x, work, t, w.in, s.alpha, s.inv_alpha);
    convolve_transposed(work, t, w, bias, stride, y, nullptr);
}

float * residual_units(float * x, int64_t t, const ResidualUnit * us, int n, float * work) {
    if (n == 0) return x;
    if (!rounds_input(*us[0].conv1)) {
        for (int j = 0; j < n; j++) {
            const Input in(*us[j].conv1, x, t);
            unit(x, work, t, us[j], in, nullptr, in);
            std::swap(x, work);
        }
        return x;
    }
    Input in(*us[0].conv1, x, t, &us[0].snake1);
    for (int j = 0; j < n; j++) {
        const ResidualUnit * next = j + 1 < n ? &us[j + 1] : nullptr;
        const Input after = next ? Input(*next->conv1, t, (j + 1) % 2) : in;
        unit(x, x, t, us[j], in, next, after);
        in = after;
    }
    return x;
}

}  // namespace sse41
}  // namespace irodori
