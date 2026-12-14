// The AVX-512 matrix products: the tiles of F32, F16, BF16 (vdpbf16ps) and int8 (vpdpbusd) products that convolutions,
// linear layers and the codec's fused residual unit run on, over the weights avx512-pack.cpp packs. A precision's
// instructions run only once the CPU is known to have them.

#include <immintrin.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <type_traits>

#include "avx512.h"
#include "numeric.h"
#include "parallel.h"

#if defined(__clang__)
#define UNROLL _Pragma("unroll")
#else
#define UNROLL _Pragma("GCC unroll 16")
#endif

namespace irodori {
namespace avx512 {

namespace {

// A tile is 12 output rows by 32 output channels for F32/F16/BF16 (24 accumulators, two weight vectors and a
// broadcast input), and 8 output rows by 48 output channels for int8 (24 int32 accumulators, three weight vectors).
constexpr int64_t kRows = 12;
constexpr int64_t kRows8 = 8;
constexpr int64_t kChunk = 96;

// GCC's register allocator fails to coalesce loop-carried vpdpbusd accumulators and emits redundant vmovdqa copies
// per iteration; a read-modify-write "+v" operand keeps all 24 accumulators in place.
inline void dpbusd(__m512i & acc, __m512i u8_a, __m512i s8_b) {
#if defined(__GNUC__) && !defined(__clang__)
    asm("vpdpbusd %2, %1, %0" : "+v"(acc) : "v"(u8_a), "v"(s8_b));
#else
    acc = _mm512_dpbusd_epi32(acc, u8_a, s8_b);
#endif
}

/** One input of a product: output row r reads input row r + offset when lo <= r < hi, and zeros otherwise. */
struct Term {
    const void * x;  // the input's rows in the format's form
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
    int64_t y_from = 0;  // the row y begins at
};

/** bf16_bits() of 16 values: the same integer rounding, a denormal to a signed zero and a NaN kept quiet. */
__m256i bf16_16(__m512 v) {
    const __m512i u = _mm512_castps_si512(v);
    const __m512i rounded = _mm512_srli_epi32(
        _mm512_add_epi32(_mm512_add_epi32(u, _mm512_set1_epi32(0x7fff)), _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1))), 16);
    const __m512i abs = _mm512_and_si512(u, _mm512_set1_epi32(0x7fffffff));
    const __m512i sign = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(0x8000));
    const __mmask16 denormal = _mm512_cmpeq_epi32_mask(_mm512_and_si512(u, _mm512_set1_epi32(0x7f800000)), _mm512_setzero_si512());
    const __mmask16 nan = _mm512_cmpgt_epi32_mask(abs, _mm512_set1_epi32(0x7f800000));
    __m512i out = _mm512_mask_mov_epi32(rounded, denormal, sign);
    out = _mm512_mask_mov_epi32(out, nan, _mm512_or_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(0x40)));
    return _mm512_cvtepi32_epi16(out);
}

__mmask16 lanes(int64_t n) { return n >= 16 ? (__mmask16) 0xffff : n <= 0 ? (__mmask16) 0 : (__mmask16) ((1u << n) - 1); }

/** Storage kept for the thread and grown as needed, left uninitialized. */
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

// The rounded inputs, one product's at a time on each thread. Allocated for each product, the codec's largest (46 MB
// for 10 s of speech) were mapped and faulted in afresh every time, 1.7% of the codec's time at int8 under 1.5 CPUs
// (2026-12-13).
// Two sets, so that the codec's residual units can round the next unit's input while they read their own.
thread_local Scratch<uint16_t> t_bf16[2];
thread_local Scratch<uint8_t> t_u8[2];
thread_local Scratch<float> t_scales[2];

/**
 * A row of a product's input in the weight's format, by the same rounding as numeric.h's, so that the plain kernels
 * multiply the same values: BF16 pairs into bf16[even(in)], or int8 offset to unsigned into u8, padded with zeros to
 * whole blocks, and its scale into *scale.
 */
void round_row(const Packed & w, const float * xr, uint16_t * bf16, uint8_t * u8, float * scale) {
    const int64_t in = w.in;
    if (w.format == Format::BF16) {
        int64_t i = 0;
        for (; i + 16 <= in; i += 16) _mm256_storeu_si256(reinterpret_cast<__m256i *>(bf16 + i), bf16_16(_mm512_loadu_ps(xr + i)));
        for (; i < in; i++) bf16[i] = bf16_bits(xr[i]);
        if (even(in) > in) bf16[in] = 0;
        return;
    }
    __m512 most = _mm512_setzero_ps();
    for (int64_t i = 0; i < in; i += 16) most = _mm512_max_ps(most, _mm512_abs_ps(_mm512_maskz_loadu_ps(lanes(in - i), xr + i)));
    const float m = _mm512_reduce_max_ps(most);
    const __m512 inverse = _mm512_set1_ps(m > 0 ? 127.0f / m : 0.0f);
    // vpdpbusd multiplies unsigned bytes: q + 128, whose extra 128 times the weights' sum is taken off.
    const __m128i offset = _mm_set1_epi8((char) 0x80);
    for (int64_t i = 0; i < blocks(in) * kBlock; i += 16) {
        const __m512 v = _mm512_maskz_loadu_ps(lanes(in - i), xr + i);
        const __m512i q = _mm512_cvt_roundps_epi32(_mm512_mul_ps(v, inverse), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(u8 + i), _mm_xor_si128(_mm512_cvtepi32_epi8(q), offset));
    }
    *scale = m / 127.0f;
}

bool rounds_input(const Packed & w) { return w.format == Format::BF16 || w.format == Format::Int8; }

/**
 * The input of a product in the weight's format: float32 as given, or each row by round_row(). With `pre`, of the
 * snake of x, taken a row at a time as it is rounded, which spares writing it out and reading it back.
 */
struct Input {
    uint16_t * bf16 = nullptr;
    uint8_t * u8 = nullptr;
    float * scales = nullptr;
    const void * x = nullptr;
    int64_t row = 0;

    /** Room for t rows of a rounding product's input in the thread's scratch `set`, each filled by round(). */
    Input(const Packed & w, int64_t t, int set) {
        if (w.format == Format::BF16) {
            row = even(w.in);
            bf16 = t_bf16[set].get(t * row);
            x = bf16;
        } else {
            row = blocks(w.in) * kBlock;
            u8 = t_u8[set].get(t * row);
            scales = t_scales[set].get(t);
            x = u8;
        }
    }

    Input(const Packed & w, const float * x_in, int64_t t, const Snake * pre = nullptr) : x(x_in) {
        if (!rounds_input(w)) return;
        *this = Input(w, t, 0);
        const int64_t in = w.in;
        parallel_for((t + kChunk - 1) / kChunk, [&](int64_t c) {
            // Row r's snake goes through the chunk's buffer.
            const std::unique_ptr<float[]> snaked(pre ? new float[(size_t) in] : nullptr);
            for (int64_t r = c * kChunk; r < std::min(t, (c + 1) * kChunk); r++) {
                if (pre) snake_row(x_in + r * in, snaked.get(), in, *pre);
                round(w, r, pre ? snaked.get() : x_in + r * in);
            }
        });
    }

    /** Row r from the values xr. */
    void round(const Packed & w, int64_t r, const float * xr) const {
        round_row(w, xr, bf16 ? bf16 + r * row : nullptr, u8 ? u8 + r * row : nullptr, scales ? scales + r : nullptr);
    }
};

int64_t row_bytes(const Packed & w) {
    switch (w.format) {
        case Format::F32: return w.in * 4;
        case Format::F16: return w.in * 4;  // its input is float32
        case Format::BF16: return even(w.in) * 2;
        case Format::Int8: return blocks(w.in) * kBlock;
    }
    return 0;
}

/** A tile's input rows of a term: rows of the input, or `zeros` where a row falls outside it. */
template <int64_t R>
void term_rows(const Term & term, int64_t r0, int64_t nr, int64_t bytes, const void * zeros, const uint8_t * xr[R],
               const float * scales = nullptr, const float * zero_scale = nullptr, const float ** xs = nullptr) {
    if (nr == R && r0 >= term.lo && r0 + R <= term.hi) {
        const int64_t first = r0 + term.offset;
        const auto * x = static_cast<const uint8_t *>(term.x) + first * bytes;
        UNROLL for (int64_t rr = 0; rr < R; rr++) {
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

template <Format F> void tile(const Product & p, int64_t r0, int64_t nr, int64_t t, const void * zeros) {
    const Packed & w = *p.w;
    const int64_t cols = std::min<int64_t>(kCols, w.out - t * kCols), ot = tiles(w.out);
    const __mmask16 m0 = lanes(cols), m1 = lanes(cols - 16);
    const __m512 b0 = _mm512_maskz_loadu_ps(m0, p.bias + t * kCols), b1 = _mm512_maskz_loadu_ps(m1, p.bias + t * kCols + 16);
    __m512 acc0[kRows], acc1[kRows];
    UNROLL for (int rr = 0; rr < kRows; rr++) {
        acc0[rr] = b0;
        acc1[rr] = b1;
    }
    const int64_t row = F == Format::BF16 ? even(w.in) : w.in;
    for (int j = 0; j < p.n_terms; j++) {
        const Term & term = p.terms[j];
        const uint8_t * xr[kRows];
        term_rows<kRows>(term, r0, nr, row_bytes(w), zeros, xr);
        if constexpr (F == Format::BF16) {
            const uint16_t * wp = static_cast<const uint16_t *>(w.values) + (term.tap * ot + t) * row * kCols;
            for (int64_t i = 0; i < row; i += 2) {
                const __m512bh w0 = (__m512bh) _mm512_loadu_si512(wp + i * kCols), w1 = (__m512bh) _mm512_loadu_si512(wp + i * kCols + 32);
                UNROLL for (int rr = 0; rr < kRows; rr++) {
                    int32_t pair;
                    std::memcpy(&pair, xr[rr] + i * 2, 4);
                    const __m512bh b = (__m512bh) _mm512_set1_epi32(pair);
                    acc0[rr] = _mm512_dpbf16_ps(acc0[rr], w0, b);
                    acc1[rr] = _mm512_dpbf16_ps(acc1[rr], w1, b);
                }
            }
        } else {
            using W = std::conditional_t<F == Format::F16, uint16_t, float>;
            const W * wp = static_cast<const W *>(w.values) + (term.tap * ot + t) * row * kCols;
            for (int64_t i = 0; i < row; i++) {
                __m512 w0, w1;
                if constexpr (F == Format::F16) {
                    w0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(wp + i * kCols)));
                    w1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(wp + i * kCols + 16)));
                } else {
                    w0 = _mm512_loadu_ps(wp + i * kCols);
                    w1 = _mm512_loadu_ps(wp + i * kCols + 16);
                }
                UNROLL for (int rr = 0; rr < kRows; rr++) {
                    const __m512 b = _mm512_set1_ps(reinterpret_cast<const float *>(xr[rr])[i]);
                    acc0[rr] = _mm512_fmadd_ps(b, w0, acc0[rr]);
                    acc1[rr] = _mm512_fmadd_ps(b, w1, acc1[rr]);
                }
            }
        }
    }
    UNROLL for (int rr = 0; rr < kRows; rr++) {
        if (rr >= nr) break;
        float * yr = p.y + (r0 + rr - p.y_from) * p.y_stride + t * kCols;
        _mm512_mask_storeu_ps(yr, m0, acc0[rr]);
        _mm512_mask_storeu_ps(yr + 16, m1, acc1[rr]);
    }
}

// One tap (term j) of an 8x48 int8 product over rows [r_begin, r_end) (at most kChunk rows so y stays in L1d).
// Keeping the tap loop outside the row loop keeps one tap's weight panel (9-37 KB in the codec) hot in L1d across all
// 12 row tiles while writing/accumulating directly into p.y with zero stack acc buffer.
template <int C, bool FirstTap>
void tap_int8_cols(const Product & p, int j, int64_t r_begin, int64_t r_end, int64_t t, int64_t cols,
                   const void * zeros, const float * zero_scale) {
    const Packed & w = *p.w;
    const int64_t ot = tiles8(w.out), padded = blocks(w.in) * kBlock;
    const Term & term = p.terms[j];
    const size_t at = (size_t) (term.tap * ot + t);
    const int8_t * wp = static_cast<const int8_t *>(w.values) + at * (size_t) padded * kCols8;

    __mmask16 mask[C];
    __m512 bias[C], cv[C];
    __m512i sum_init[C];
    UNROLL for (int c = 0; c < C; c++) {
        mask[c] = lanes(cols - c * 16);
        if constexpr (FirstTap) bias[c] = _mm512_maskz_loadu_ps(mask[c], p.bias + t * kCols8 + c * 16);
        cv[c] = _mm512_loadu_ps(w.scales.data() + at * kCols8 + c * 16);
        sum_init[c] = _mm512_loadu_si512(w.sums.data() + at * kCols8 + c * 16);
    }

    for (int64_t r0 = r_begin; r0 < r_end; r0 += kRows8) {
        const int64_t nr = std::min<int64_t>(kRows8, r_end - r0);
        __m512i iv[kRows8][C];
        UNROLL for (int rr = 0; rr < kRows8; rr++) {
            UNROLL for (int c = 0; c < C; c++) iv[rr][c] = sum_init[c];
        }
        const float * xs[kRows8];
        if (nr == kRows8 && r0 >= term.lo && r0 + kRows8 <= term.hi) {
            const int64_t first = r0 + term.offset;
            const uint8_t * xb = static_cast<const uint8_t *>(term.x) + first * padded;
            UNROLL for (int rr = 0; rr < kRows8; rr++) xs[rr] = p.x_scales + first + rr;
            for (int64_t k = 0; k < padded; k += 4) {
                const int8_t * wk = wp + k * kCols8;
                __m512i wv[C];
                UNROLL for (int c = 0; c < C; c++) wv[c] = _mm512_loadu_si512(wk + c * 64);
                UNROLL for (int rr = 0; rr < kRows8; rr++) {
                    int32_t four;
                    std::memcpy(&four, xb + rr * padded + k, 4);
                    const __m512i x4 = _mm512_set1_epi32(four);
                    UNROLL for (int c = 0; c < C; c++) dpbusd(iv[rr][c], x4, wv[c]);
                }
            }
        } else {
            const uint8_t * xr[kRows8];
            term_rows<kRows8>(term, r0, nr, padded, zeros, xr, p.x_scales, zero_scale, xs);
            for (int64_t k = 0; k < padded; k += 4) {
                const int8_t * wk = wp + k * kCols8;
                __m512i wv[C];
                UNROLL for (int c = 0; c < C; c++) wv[c] = _mm512_loadu_si512(wk + c * 64);
                UNROLL for (int rr = 0; rr < kRows8; rr++) {
                    int32_t four;
                    std::memcpy(&four, xr[rr] + k, 4);
                    const __m512i x4 = _mm512_set1_epi32(four);
                    UNROLL for (int c = 0; c < C; c++) dpbusd(iv[rr][c], x4, wv[c]);
                }
            }
        }
        UNROLL for (int rr = 0; rr < kRows8; rr++) {
            if (rr >= nr) break;
            const __m512 scale = _mm512_set1_ps(*xs[rr]);
            float * yr = p.y + (r0 + rr - p.y_from) * p.y_stride + t * kCols8;
            UNROLL for (int c = 0; c < C; c++) {
                __m512 base;
                if constexpr (FirstTap) {
                    base = bias[c];
                } else {
                    base = _mm512_maskz_loadu_ps(mask[c], yr + c * 16);
                }
                _mm512_mask_storeu_ps(yr + c * 16, mask[c], _mm512_fmadd_ps(_mm512_cvtepi32_ps(iv[rr][c]), _mm512_mul_ps(cv[c], scale), base));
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
        if (cols > 32) {
            tap_int8_cols<3, true>(p, 0, rb, re, t, cols, zeros, zero_scale);
            for (int j = 1; j < p.n_terms; j++) tap_int8_cols<3, false>(p, j, rb, re, t, cols, zeros, zero_scale);
        } else if (cols > 16) {
            tap_int8_cols<2, true>(p, 0, rb, re, t, cols, zeros, zero_scale);
            for (int j = 1; j < p.n_terms; j++) tap_int8_cols<2, false>(p, j, rb, re, t, cols, zeros, zero_scale);
        } else {
            tap_int8_cols<1, true>(p, 0, rb, re, t, cols, zeros, zero_scale);
            for (int j = 1; j < p.n_terms; j++) tap_int8_cols<1, false>(p, j, rb, re, t, cols, zeros, zero_scale);
        }
    }
}

int64_t output_tiles(const Packed & w) { return w.format == Format::Int8 ? tiles8(w.out) : tiles(w.out); }

/** The tiles of p's output columns t_begin to t_end over rows r_begin to r_end. */
void run_rows(const Product & p, int64_t r_begin, int64_t r_end, int64_t t_begin, int64_t t_end, const void * zeros,
              const float * zero_scale) {
    const Format f = p.w->format;
    if (f == Format::Int8) {
        for (int64_t t = t_begin; t < t_end; t++) run_int8_tile(p, r_begin, r_end, t, zeros, zero_scale);
        return;
    }
    for (int64_t t = t_begin; t < t_end; t++) {
        for (int64_t r = r_begin; r < r_end; r += kRows) {
            const int64_t nr = std::min(kRows, r_end - r);
            switch (f) {
                case Format::F32: tile<Format::F32>(p, r, nr, t, zeros); break;
                case Format::F16: tile<Format::F16>(p, r, nr, t, zeros); break;
                case Format::BF16: tile<Format::BF16>(p, r, nr, t, zeros); break;
                case Format::Int8: break;
            }
        }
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
    // Enough jobs for every thread to take several, when the rows alone are too few.
    const int64_t want = 8 * (int64_t) threads();
    std::vector<Job> jobs;
    // For linear layers with moderate row counts and enough output tiles, partition along output columns only so each
    // weight panel is streamed once across all rows instead of once per kChunk.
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

/** conv1d's product: output row r of tap j reads input row r + j d - (k - 1) d / 2, zero beyond the input. */
Product convolution(const Input & in, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y) {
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

// The fused residual unit's buffers for a chunk of rows: conv1's output, conv2's input and output.
thread_local Scratch<float> t_unit_h, t_unit_x, t_unit_a, t_unit_scales;
thread_local Scratch<uint16_t> t_unit_bf16;
thread_local Scratch<uint8_t> t_unit_u8;

/**
 * A residual unit a chunk of kChunk rows at a time: conv1's rows from its input `in`, then the snake of them rounded,
 * conv2 and the sum, while the chunk is in the cache. With `next`, the next unit's input is rounded from the chunk's
 * sums into `after` too, as conv1's taps reach across chunks and so need all rows rounded before them.
 * Unfused, conv2 and the sum streamed each layer's activations through memory again, conv2 at 20 to 34% of vpdpbusd's
 * peak where conv1 ran at 56 to 74%; fused, the codec of the 20 sentences took 19.81 s where it took 22.62 at int8
 * under 1.5 CPUs with 2 threads (development machine, 2026-12-13).
 */
void unit(float * x, int64_t t, const ResidualUnit & u, const Input & in, const ResidualUnit * next, const Input & after) {
    const Packed & w1 = *u.conv1, & w2 = *u.conv2;
    if (w2.k != 1 || w2.in != w1.out || w2.out != w1.in) {
        throw std::logic_error("a residual unit's conv2 is not a linear layer back to its input");
    }
    const Product p1 = convolution(in, t, w1, u.bias1, u.dilation, nullptr);
    const int64_t c = w1.in, mid = w1.out, nb = blocks(mid);
    const std::vector<uint8_t> zeros((size_t) std::max(row_bytes(w1), row_bytes(w2)), 0);
    const float zero_scale = 0.0f;
    parallel_for((t + kChunk - 1) / kChunk, [&](int64_t chunk) {
        const int64_t r0 = chunk * kChunk, n = std::min(kChunk, t - r0);
        Product q1 = p1;
        q1.y = t_unit_h.get(kChunk * mid);
        q1.y_from = r0;
        run_rows(q1, r0, r0 + n, 0, output_tiles(w1), zeros.data(), &zero_scale);

        uint16_t * bf16 = w2.format == Format::BF16 ? t_unit_bf16.get(kChunk * even(mid)) : nullptr;
        uint8_t * u8 = w2.format == Format::Int8 ? t_unit_u8.get(kChunk * nb * kBlock) : nullptr;
        float * scales = w2.format == Format::Int8 ? t_unit_scales.get(kChunk) : nullptr;
        float * snaked = t_unit_x.get(kChunk * std::max(mid, c));
        for (int64_t i = 0; i < n; i++) {
            float * s = snaked + i * mid;
            snake_row(q1.y + i * mid, s, mid, u.snake2);
            if (!rounds_input(w2)) continue;
            round_row(w2, s, bf16 ? bf16 + i * even(mid) : nullptr, u8 ? u8 + i * nb * kBlock : nullptr,
                      scales ? scales + i : nullptr);
        }
        const void * x2 = bf16 ? (const void *) bf16 : u8 ? (const void *) u8 : (const void *) snaked;
        float * a = t_unit_a.get(kChunk * c);
        Product q2{a, c, n, &w2, u.bias2, scales, {{x2, 0, 0, n, 0}}, 1};
        run_rows(q2, 0, n, 0, output_tiles(w2), zeros.data(), &zero_scale);
        float * xr = x + r0 * c;
        for (int64_t i = 0; i < n * c; i += 16) {
            const __mmask16 m = lanes(n * c - i);
            _mm512_mask_storeu_ps(xr + i, m, _mm512_add_ps(_mm512_maskz_loadu_ps(m, xr + i), _mm512_maskz_loadu_ps(m, a + i)));
        }
        if (!next) return;
        for (int64_t i = 0; i < n; i++) {
            snake_row(xr + i * c, snaked, c, next->snake1);
            after.round(*next->conv1, r0 + i, snaked);
        }
    });
}

/**
 * The units one after another. Where the products round their input, each unit rounds the next one's as it writes
 * its sums, into the other scratch set, which spares reading the layer back for it; where they multiply float32,
 * snake1 is written to work for each unit, as the next one's would take another buffer of the layer.
 */
void units(float * x, int64_t t, const ResidualUnit * us, int n, float * work) {
    if (n == 0) return;
    if (!rounds_input(*us[0].conv1)) {
        for (int j = 0; j < n; j++) {
            snake(x, work, t, us[j].conv1->in, us[j].snake1.alpha, us[j].snake1.inv_alpha);
            const Input in(*us[j].conv1, work, t);
            unit(x, t, us[j], in, nullptr, in);
        }
        return;
    }
    Input in(*us[0].conv1, x, t, &us[0].snake1);
    for (int j = 0; j < n; j++) {
        const ResidualUnit * next = j + 1 < n ? &us[j + 1] : nullptr;
        const Input after = next ? Input(*next->conv1, t, (j + 1) % 2) : in;
        unit(x, t, us[j], in, next, after);
        in = after;
    }
}

void convolve_transposed(const float * x, int64_t t, const Packed & w, const float * bias, int64_t stride, float * y,
                         const Snake * pre) {
    // Output sample f * s + j of phase j is tap j + s/2 of input frame f, plus tap j + s/2 + s of frame f - 1 in the
    // first half of the phases or tap j - s/2 of frame f + 1 in the second: two terms per phase.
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

void residual_units(float * x, int64_t t, const ResidualUnit * us, int n, float * work) { units(x, t, us, n, work); }

}  // namespace avx512
}  // namespace irodori
