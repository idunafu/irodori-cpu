// The codec's own kernels of the ARM sets: conv_out's single output channel, and the residual units that run conv1, the
// snake, conv2 and the sum a chunk of rows at a time, as the AVX-512 set does.

#include <cstring>
#include <stdexcept>

#include "neon-products.h"

namespace irodori::neon {

namespace {

thread_local std::vector<uint8_t> t_dense_zeros;

template <bool Wbf16, bool Xbf16, int N>
void dense_fp_rows(const Product & p, int64_t r0, int64_t bytes, int64_t in, const uint8_t * zeros) {
    const Packed & w = *p.w;
    const uint16x8_t zero16 = vdupq_n_u16(0);
    float32x4_t acc0[N], acc1[N];
    UNROLL for (int i = 0; i < N; i++) {
        acc0[i] = set(0);
        acc1[i] = set(0);
    }
    for (int j = 0; j < p.n_terms; j++) {
        const Term & term = p.terms[j];
        const uint8_t * x[N];
        if (r0 >= term.lo && r0 + N <= term.hi) {
            const uint8_t * base = term.x + (r0 + term.offset) * bytes;
            UNROLL for (int i = 0; i < N; i++) x[i] = base + i * bytes;
        } else {
            UNROLL for (int i = 0; i < N; i++) {
                const int64_t r = r0 + i;
                x[i] = r >= term.lo && r < term.hi ? term.x + (r + term.offset) * bytes : zeros;
            }
        }
        int64_t k = 0;
        for (; k + 8 <= w.in; k += 8) {
            float32x4_t w0, w1;
            if constexpr (Wbf16) {
                const uint16x8_t wh = vld1q_u16(static_cast<const uint16_t *>(w.values) + term.tap * in + k);
                w0 = vreinterpretq_f32_u16(vzip1q_u16(zero16, wh));
                w1 = vreinterpretq_f32_u16(vzip2q_u16(zero16, wh));
            } else {
                const float * wp = static_cast<const float *>(w.values) + term.tap * in + k;
                w0 = vld1q_f32(wp);
                w1 = vld1q_f32(wp + 4);
            }
            UNROLL for (int i = 0; i < N; i++) {
                if constexpr (Xbf16) {
                    const uint16x8_t xh = vld1q_u16(reinterpret_cast<const uint16_t *>(x[i]) + k);
                    acc0[i] = vfmaq_f32(acc0[i], w0, vreinterpretq_f32_u16(vzip1q_u16(zero16, xh)));
                    acc1[i] = vfmaq_f32(acc1[i], w1, vreinterpretq_f32_u16(vzip2q_u16(zero16, xh)));
                } else {
                    const float * xp = reinterpret_cast<const float *>(x[i]) + k;
                    acc0[i] = vfmaq_f32(acc0[i], w0, vld1q_f32(xp));
                    acc1[i] = vfmaq_f32(acc1[i], w1, vld1q_f32(xp + 4));
                }
            }
        }
        for (; k < w.in; k += 4) {
            const float32x4_t wv = Wbf16
                ? vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(static_cast<const uint16_t *>(w.values) + term.tap * in + k), 16))
                : vld1q_f32(static_cast<const float *>(w.values) + term.tap * in + k);
            UNROLL for (int i = 0; i < N; i++) {
                const float32x4_t xv = Xbf16
                    ? vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(reinterpret_cast<const uint16_t *>(x[i]) + k), 16))
                    : load(reinterpret_cast<const float *>(x[i]) + k, w.in - k);
                acc0[i] = vfmaq_f32(acc0[i], wv, xv);
            }
        }
    }
    const float bias0 = p.bias[0];
    UNROLL for (int i = 0; i < N; i++) p.y[(r0 + i - p.y_from) * p.y_stride] = bias0 + vaddvq_f32(vaddq_f32(acc0[i], acc1[i]));
}

template <bool Wbf16, bool Xbf16>
void run_dense_fp(const Product & p, int64_t r_begin, int64_t r_end, int64_t bytes, int64_t in, const uint8_t * zeros) {
    int64_t r0 = r_begin;
    for (; r0 + 4 <= r_end; r0 += 4) dense_fp_rows<Wbf16, Xbf16, 4>(p, r0, bytes, in, zeros);
    switch (r_end - r0) {
        case 1: dense_fp_rows<Wbf16, Xbf16, 1>(p, r0, bytes, in, zeros); break;
        case 2: dense_fp_rows<Wbf16, Xbf16, 2>(p, r0, bytes, in, zeros); break;
        case 3: dense_fp_rows<Wbf16, Xbf16, 3>(p, r0, bytes, in, zeros); break;
        default: break;
    }
}

}  // namespace

void run_dense(const Isa & isa, const Product & p, int64_t r_begin, int64_t r_end) {
    const Packed & w = *p.w;
    const Form f = form(isa, w.format);
    const int64_t bytes = row_bytes(f, w.in), in = padded(w.format == Format::Int8 ? Form::Int8 : Form::BF16, w.in);
    if ((int64_t) t_dense_zeros.size() < bytes) t_dense_zeros.assign((size_t) bytes, 0);
    const uint8_t * zeros = t_dense_zeros.data();
    if (w.format == Format::Int8) {
        constexpr int kAtOnce = 4;
        const float bias0 = p.bias[0];
        for (int64_t r0 = r_begin; r0 < r_end; r0 += kAtOnce) {
            const int n = (int) std::min<int64_t>(kAtOnce, r_end - r0);
            float y[kAtOnce];
            for (int i = 0; i < n; i++) y[i] = bias0;
            for (int j = 0; j < p.n_terms; j++) {
                const Term & term = p.terms[j];
                const int8_t * x[kAtOnce];
                float scales[kAtOnce];
                if (r0 >= term.lo && r0 + n <= term.hi) {
                    const uint8_t * base = term.x + (r0 + term.offset) * bytes;
                    const float * sp = p.x_scales ? p.x_scales + r0 + term.offset : nullptr;
                    for (int i = 0; i < n; i++) {
                        x[i] = reinterpret_cast<const int8_t *>(base + i * bytes);
                        scales[i] = sp ? sp[i] : 0.0f;
                    }
                } else {
                    for (int i = 0; i < n; i++) {
                        const int64_t r = r0 + i;
                        const bool there = r >= term.lo && r < term.hi;
                        x[i] = reinterpret_cast<const int8_t *>(there ? term.x + (r + term.offset) * bytes : zeros);
                        scales[i] = there && p.x_scales ? p.x_scales[r + term.offset] : 0.0f;
                    }
                }
                int32_t sums[kAtOnce];
                isa.dot_int8(x, n, static_cast<const int8_t *>(w.values) + term.tap * in, in, sums);
                const float ws = w.scales[(size_t) term.tap];
                for (int i = 0; i < n; i++) y[i] = std::fma((float) sums[i], ws * scales[i], y[i]);
            }
            for (int i = 0; i < n; i++) p.y[(r0 + i - p.y_from) * p.y_stride] = y[i];
        }
        return;
    }
    if (w.format == Format::BF16) {
        if (f == Form::BF16) run_dense_fp<true, true>(p, r_begin, r_end, bytes, in, zeros);
        else run_dense_fp<true, false>(p, r_begin, r_end, bytes, in, zeros);
    } else {
        run_dense_fp<false, false>(p, r_begin, r_end, bytes, in, zeros);
    }
}

namespace {

thread_local Scratch<float> t_unit_h, t_unit_x, t_unit_a, t_unit_scales;
thread_local Scratch<uint8_t> t_unit_rows;

/**
 * A residual unit a chunk of kChunk rows at a time: conv1's rows from its input `in`, then the snake of them in conv2's
 * form, conv2 and the sum, while the chunk is in the cache. With `next`, the next unit's input is rounded from the
 * chunk's sums into `after` too, as conv1's taps reach across chunks and so need all rows rounded before them. At f32
 * the snake of conv1's rows is taken here, the neighbours its taps read included.
 */
void unit(const Isa & isa, const float * x, float * out, int64_t t, const ResidualUnit & u, const Input & in, const ResidualUnit * next, const Input & after) {
    const Packed & w1 = *u.conv1, & w2 = *u.conv2;
    if (w2.k != 1 || w2.in != w1.out || w2.out != w1.in) throw std::logic_error("a residual unit's conv2 is not a linear layer back to its input");
    const Product p1 = convolution(in, t, w1, u.bias1, u.dilation, nullptr);
    const int64_t c = w1.in, mid = w1.out;
    const Form f2 = form(isa, w2.format);
    const int64_t bytes2 = row_bytes(f2, mid);
    const int64_t ot1 = panels(w1.out, layout(isa, w1.format)), ot2 = panels(w2.out, layout(isa, w2.format));
    const int64_t tile_rows = std::max(layout(isa, w1.format).rows, layout(isa, w2.format).rows);
    const int64_t max_tiles = kChunk / tile_rows, n_tiles = (t + tile_rows - 1) / tile_rows;
    const int64_t want = in_parallel() ? 1 : std::max<int64_t>(1, threads());
    // Keep at least one chunk per thread (aligned to whole tiles, each at most kChunk rows) so short blocks like blk.0 use every core.
    const int64_t n_chunks = std::max<int64_t>((n_tiles + max_tiles - 1) / max_tiles, std::min<int64_t>(want, n_tiles));
    parallel_for(n_chunks, [&](int64_t chunk) {
        const int64_t r0 = (chunk * n_tiles / n_chunks) * tile_rows;
        const int64_t r1 = std::min(t, ((chunk + 1) * n_tiles / n_chunks) * tile_rows);
        const int64_t n = r1 - r0;
        Product q1 = p1;
        if (!rounds_input(w1)) {
            const int64_t lo = std::max<int64_t>(0, r0 + q1.terms[0].offset);
            const int64_t hi = std::min(t, r0 + n + q1.terms[q1.n_terms - 1].offset);
            float * local = t_unit_x.get((hi - lo) * c);
            for (int64_t r = lo; r < hi; r++) snake_row(x + r * c, local + (r - lo) * c, c, u.snake1);
            for (int j = 0; j < q1.n_terms; j++) {
                q1.terms[j].x = reinterpret_cast<const uint8_t *>(local);
                q1.terms[j].offset -= lo;
            }
        }
        q1.y = t_unit_h.get(kChunk * mid);
        q1.y_from = r0;
        run_rows(isa, q1, r0, r0 + n, 0, ot1);

        uint8_t * rows2 = t_unit_rows.get(kChunk * bytes2);
        float * scales = w2.format == Format::Int8 ? t_unit_scales.get(kChunk) : nullptr;
        float * tmp = t_unit_x.get(std::max(mid, c));
        for (int64_t i = 0; i < n; i++) snake_round_row(f2, mid, q1.y + i * mid, u.snake2, tmp, rows2 + i * bytes2, scales ? scales + i : nullptr);
        float * a = t_unit_a.get(kChunk * c);
        const Product q2{a, c, n, &w2, u.bias2, scales, {{rows2, 0, 0, n, 0}}, 1};
        run_rows(isa, q2, 0, n, 0, ot2);
        for (int64_t i = 0; i < n; i++) {
            const float * xr = x + (r0 + i) * c;
            float * yr = out + (r0 + i) * c;
            if (next) {
                add_snake_round_row(after.form, c, xr, a + i * c, yr, next->snake1, tmp, after.row(r0 + i), after.scale(r0 + i));
            } else {
                for (int64_t k = 0; k < c; k += 4) store(yr + k, vaddq_f32(load(xr + k, c - k), load(a + i * c + k, c - k)), c - k);
            }
        }
    });
}

}  // namespace

void release_codec_scratch() {
    std::vector<uint8_t>().swap(t_dense_zeros);
    t_unit_h = {};
    t_unit_x = {};
    t_unit_a = {};
    t_unit_scales = {};
    t_unit_rows = {};
}

float * residual_units(const Isa & isa, float * x, int64_t t, const ResidualUnit * us, int n, float * work) {
    if (n == 0) return x;
    if (us[0].spectrum) {
        for (int j = 0; j < n; j++) {
            if (!us[j].spectrum) throw std::logic_error("a block's residual units run all through the DFT or none");
            spectral_unit(isa, x, t, us[j]);
        }
        return x;
    }
    if (!rounds_input(*us[0].conv1)) {
        // x stays as it is until every thread has read its neighbours.
        for (int j = 0; j < n; j++) {
            const Input in(isa, *us[j].conv1, x, t);
            unit(isa, x, work, t, us[j], in, nullptr, in);
            std::swap(x, work);
        }
        return x;
    }
    Input in(isa, *us[0].conv1, x, t, &us[0].snake1);
    for (int j = 0; j < n; j++) {
        const ResidualUnit * next = j + 1 < n ? &us[j + 1] : nullptr;
        const Input after = next ? Input(isa, *next->conv1, t, (j + 1) % 2) : in;
        unit(isa, x, x, t, us[j], in, next, after);
        in = after;
    }
    return x;
}

}  // namespace irodori::neon
