// The codec's own AVX2 kernels: conv_out's single output channel, and the residual units that run conv1, the snake,
// conv2 and the sum a chunk of rows at a time.

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "numeric.h"
#include "products.h"

namespace irodori::avx2 {

// Single-output-channel convolution (codec.dec.conv_out, 96 -> 1 k=7): dense weight extraction uses all 8 SIMD lanes
// across `in` instead of leaving 7 of 8 output lanes masked.
void run_rows_out1(const Product & p, int64_t r_begin, int64_t r_end, const void * zeros) {
    const Packed & w = *p.w;
    const Format f = w.format;
    const float bias0 = p.bias[0];
    const int64_t ot = tiles(w.out), padded = (w.in + 7) / 8 * 8;
    std::vector<float> w_flat((size_t) p.n_terms * (size_t) padded, 0.0f);
    for (int j = 0; j < p.n_terms; j++) {
        float * dst = w_flat.data() + (size_t) j * (size_t) padded;
        if (f == Format::Q8_0) {
            const auto * panels = static_cast<const Q8Panel *>(w.values);
            const int64_t nb = w.in / kQ8Block;
            for (int64_t b = 0; b < nb; b++) {
                const float s = f16_to_f32(panels[b].d[0]);
                for (int64_t i = 0; i < kQ8Block; i++) dst[b * kQ8Block + i] = s * panels[b].q[i][0];
            }
        } else if (f == Format::F16) {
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
        __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
        for (int j = 0; j < p.n_terms; j++) {
            const uint8_t * xr[4];
            term_rows<4>(p.terms[j], r, nr, bytes, zeros, xr);
            const float * wf = w_flat.data() + (size_t) j * (size_t) padded;
            for (int64_t i = 0; i < w.in; i += 8) {
                const int64_t rem = w.in - i;
                const __m256 wv = _mm256_loadu_ps(wf + i);
                IRODORI_AVX2_UNROLL for (int rr = 0; rr < 4; rr++) {
                    acc[rr] = _mm256_fmadd_ps(wv, load_ps_tail(reinterpret_cast<const float *>(xr[rr]) + i, rem), acc[rr]);
                }
            }
        }
        for (int64_t rr = 0; rr < nr; rr++) p.y[r + rr - p.y_from] = bias0 + hsum_ps(acc[rr]);
    }
}

namespace {

thread_local Scratch<float> t_unit_h, t_unit_x, t_unit_a, t_unit_scales;
thread_local Scratch<uint16_t> t_unit_bf16;
thread_local Scratch<uint8_t> t_unit_u8;
thread_local Scratch<int16_t> t_unit_i16;

void unit(const Products & products, const float * x, float * out, int64_t t, const ResidualUnit & u, const Input & in,
          const ResidualUnit * next, const Input & after) {
    const Packed & w1 = *u.conv1, & w2 = *u.conv2;
    if (w2.k != 1 || w2.in != w1.out || w2.out != w1.in) {
        throw std::logic_error("a residual unit's conv2 is not a linear layer back to its input");
    }
    const Product p1 = convolution(in, t, w1, u.bias1, u.dilation, nullptr);
    const int64_t c = w1.in, mid = w1.out, nb = blocks(mid);
    const std::vector<uint8_t> zeros((size_t) std::max(products.row_bytes(w1), products.row_bytes(w2)), 0);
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
        products.run_rows(q1, r0, r0 + n, 0, products.output_tiles(w1), zeros.data(), &zero_scale);

        uint16_t * bf16 = w2.format == Format::BF16 ? t_unit_bf16.get(kChunk * even(mid)) : nullptr;
        uint8_t * q8 = w2.format == Format::Int8
                           ? (products.vnni ? t_unit_u8.get(kChunk * nb * kBlock)
                                            : reinterpret_cast<uint8_t *>(t_unit_i16.get(kChunk * nb * kBlock)))
                           : nullptr;
        const int64_t q8_stride = nb * kBlock * (products.vnni ? 1 : 2);
        float * scales = w2.format == Format::Int8 ? t_unit_scales.get(kChunk) : nullptr;
        float * snaked = t_unit_x.get(rounds_input(w2) ? std::max(mid, c) : kChunk * std::max(mid, c));
        if (rounds_input(w2)) {
            for (int64_t i = 0; i < n; i++) {
                snake_round_row(w2, q1.y + i * mid, u.snake2, snaked, bf16 ? bf16 + i * even(mid) : nullptr,
                                q8 ? q8 + i * q8_stride : nullptr, products.vnni, scales ? scales + i : nullptr);
            }
        } else {
            for (int64_t i = 0; i < n; i++) snake_row(q1.y + i * mid, snaked + i * mid, mid, u.snake2);
        }
        const void * x2 = bf16 ? (const void *) bf16 : q8 ? (const void *) q8 : (const void *) snaked;
        float * a = t_unit_a.get(kChunk * c);
        Product q2{a, c, n, &w2, u.bias2, scales, {{x2, 0, 0, n, 0}}, 1};
        products.run_rows(q2, 0, n, 0, products.output_tiles(w2), zeros.data(), &zero_scale);
        const float * xr = x + r0 * c;
        float * yr = out + r0 * c;
        if (!next) {
            int64_t i = 0;
            for (; i + 8 <= n * c; i += 8) {
                _mm256_storeu_ps(yr + i, _mm256_add_ps(_mm256_loadu_ps(xr + i), _mm256_loadu_ps(a + i)));
            }
            if (i < n * c) {
                const int64_t rem = n * c - i;
                store_ps_tail(yr + i, rem, _mm256_add_ps(load_ps_tail(xr + i, rem), load_ps_tail(a + i, rem)));
            }
            return;
        }
        for (int64_t i = 0; i < n; i++) {
            add_snake_round_row(*next->conv1, xr + i * c, a + i * c, yr + i * c, next->snake1, snaked,
                                after.bf16 ? after.bf16 + (r0 + i) * after.row : nullptr,
                                after.q8 ? after.q8 + (r0 + i) * after.row : nullptr, products.vnni,
                                after.scales ? after.scales + r0 + i : nullptr);
        }
    });
}

}  // namespace

void release_codec_scratch() {
    t_unit_h = {};
    t_unit_x = {};
    t_unit_a = {};
    t_unit_scales = {};
    t_unit_bf16 = {};
    t_unit_u8 = {};
    t_unit_i16 = {};
}

float * Products::residual_units(float * x, int64_t t, const ResidualUnit * us, int n, float * work) const {
    if (n == 0) return x;
    if (us[0].spectrum) {
        for (int j = 0; j < n; j++) {
            if (!us[j].spectrum) throw std::logic_error("a block's residual units run all through the DFT or none");
            spectral_unit(x, t, us[j]);
        }
        return x;
    }
    if (!rounds_input(*us[0].conv1)) {
        for (int j = 0; j < n; j++) {
            const Input in(*us[j].conv1, x, t, vnni);
            unit(*this, x, work, t, us[j], in, nullptr, in);
            std::swap(x, work);
        }
        return x;
    }
    Input in(*us[0].conv1, x, t, vnni, &us[0].snake1);
    for (int j = 0; j < n; j++) {
        const ResidualUnit * next = j + 1 < n ? &us[j + 1] : nullptr;
        const Input after = next ? Input(*next->conv1, t, (j + 1) % 2, vnni) : in;
        unit(*this, x, x, t, us[j], in, next, after);
        in = after;
    }
    return x;
}

}  // namespace irodori::avx2
