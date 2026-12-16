#pragma once

// What the AVX2 products share with the codec's kernels (codec.cpp) and spectral convolutions (spectral.cpp):
// a product's terms, its input rounded for the weight's format, the thread's scratch and the runs of tiles.

#include <immintrin.h>

#include <algorithm>
#include <vector>

#include "avx2.h"
#include "parallel.h"

namespace irodori::avx2 {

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

/** Storage kept for the thread and grown as needed, left uninitialized. */
template <typename T> class Scratch {
public:
    T * get(int64_t n) {
        if (n > size_) {
            data_ = allocate_pages<T>((size_t) n);
            size_ = n;
        }
        return data_.get();
    }

private:
    Pages<T> data_;
    int64_t size_ = 0;
};

// Two sets so the codec's residual units can round the next unit's input while reading their own.
extern thread_local Scratch<uint16_t> t_bf16[2];
extern thread_local Scratch<uint8_t> t_u8[2];
extern thread_local Scratch<int16_t> t_i16[2];
extern thread_local Scratch<float> t_scales[2];
extern thread_local Scratch<float> t_pre_row;

inline bool rounds_input(const Packed & w) { return w.format == Format::BF16 || w.format == Format::Int8; }

struct Input {
    uint16_t * bf16 = nullptr;
    uint8_t * q8 = nullptr;  // byte pointer to uint8_t rows (vnni) or int16_t rows (pure AVX2)
    float * scales = nullptr;
    const void * x = nullptr;
    int64_t row = 0;         // elements per row (bf16) or bytes per row (q8)
    bool vnni = false;

    Input(const Packed & w, int64_t t, int set, bool use_vnni) : vnni(use_vnni) {
        if (w.format == Format::BF16) {
            row = even(w.in);
            bf16 = t_bf16[set].get(t * row);
            x = bf16;
        } else {
            const int64_t padded = blocks(w.in) * kBlock;
            if (use_vnni) {
                row = padded;
                q8 = t_u8[set].get(t * padded);
            } else {
                row = padded * 2;
                q8 = reinterpret_cast<uint8_t *>(t_i16[set].get(t * padded));
            }
            scales = t_scales[set].get(t);
            x = q8;
        }
    }

    Input(const Packed & w, const float * x_in, int64_t t, bool use_vnni, const Snake * pre = nullptr,
          const RmsModulate * mod = nullptr)
        : x(x_in), vnni(use_vnni) {
        if (!rounds_input(w)) return;
        *this = Input(w, t, 0, use_vnni);
        const int64_t in = w.in;
        const int64_t chunk = std::max<int64_t>(1, std::min<int64_t>(kChunk, (t + 4 * threads() - 1) / (4 * threads())));
        parallel_for((t + chunk - 1) / chunk, [&](int64_t c) {
            float * tmp = ((pre || mod) && w.format == Format::Int8) ? t_pre_row.get(in) : nullptr;
            for (int64_t r = c * chunk; r < std::min(t, (c + 1) * chunk); r++) {
                if (mod) {
                    round_modulated_row(w, x_in + r * in, *mod, tmp, bf16 ? bf16 + r * row : nullptr,
                                        q8 ? q8 + r * row : nullptr, vnni, scales ? scales + r : nullptr);
                } else if (pre) {
                    snake_round_row(w, x_in + r * in, *pre, tmp, bf16 ? bf16 + r * row : nullptr,
                                    q8 ? q8 + r * row : nullptr, vnni, scales ? scales + r : nullptr);
                } else {
                    round(w, r, x_in + r * in);
                }
            }
        });
    }

    void round(const Packed & w, int64_t r, const float * xr) const {
        round_row(w, xr, bf16 ? bf16 + r * row : nullptr, q8 ? q8 + r * row : nullptr, vnni, scales ? scales + r : nullptr);
    }
};

inline int64_t row_bytes(const Packed & w, bool vnni = true) {
    switch (w.format) {
        case Format::F32:
        case Format::F16:
        case Format::Q8_0: return w.in * 4;  // its input is float32
        case Format::BF16: return even(w.in) * 2;
        case Format::Int8: return blocks(w.in) * kBlock * (vnni ? 1 : 2);
    }
    return 0;
}

template <int64_t R>
void term_rows(const Term & term, int64_t r0, int64_t nr, int64_t bytes, const void * zeros, const uint8_t * xr[R],
               const float * scales = nullptr, const float * zero_scale = nullptr, const float ** xs = nullptr) {
    if (nr == R && r0 >= term.lo && r0 + R <= term.hi) {
        const int64_t first = r0 + term.offset;
        const auto * x = static_cast<const uint8_t *>(term.x) + first * bytes;
        IRODORI_AVX2_UNROLL for (int64_t rr = 0; rr < R; rr++) {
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

using Rows = void(const Product &, int64_t, int64_t, int64_t, int64_t, const void *, const float *);
Rows run_avx2_int8;
#if defined(IRODORI_HAVE_AVX_VNNI)
Rows run_avx2_vnni;
#endif

struct Products {
    Rows * int8;
    bool vnni = false;

    int64_t output_tiles(const Packed & w) const { return w.format == Format::Int8 ? tiles8(w.out) : tiles(w.out); }
    int64_t row_bytes(const Packed & w) const { return avx2::row_bytes(w, vnni); }

    void conv1d(const float * x, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y) const;
    void conv1d_spectral(const float * x, int64_t t, const Packed * bins, const float * bias, int64_t dilation, float * y) const;
    void linear_group(const float * x, int64_t t, const LinearOut * outs, int n, const RmsModulate * mod, float * work) const;
    void conv_transpose(const float * x, int64_t t, const Packed & w, const float * bias, int64_t stride, float * y) const;
    void snake_conv1d(const float * x, int64_t t, const Snake & s, float * work, const Packed & w, const float * bias,
                      int64_t dilation, float * y) const;
    void snake_conv_transpose(const float * x, int64_t t, const Snake & s, float * work, const Packed & w, const float * bias,
                              int64_t stride, float * y) const;
    float * residual_units(float * x, int64_t t, const ResidualUnit * us, int n, float * work) const;

    void run_rows(const Product & p, int64_t r_begin, int64_t r_end, int64_t t_begin, int64_t t_end, const void * zeros,
                  const float * zero_scale) const;
    void run(const std::vector<Product> & ps) const;
    void spectral_unit(float * x, int64_t t, const ResidualUnit & u) const;
};

void run_rows_out1(const Product & p, int64_t r_begin, int64_t r_end, const void * zeros);
Product convolution(const Input & in, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y);

}  // namespace irodori::avx2
