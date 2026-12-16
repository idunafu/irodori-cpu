// The neon set's matrix products, on ARMv8.0's Advanced SIMD alone: tiles of 6 output rows by 16 channels for float32
// sums (24 accumulators, four weight vectors and a broadcast input), and of 4 by 16 for int8, which has no dot product
// there. The tiles of F32, F16 and Q8_0 weights serve the sets above it too.

#include <arm_neon.h>

#include <cstring>

#include "neon-block.h"

#if defined(__clang__)
#define UNROLL _Pragma("unroll")
#else
#define UNROLL _Pragma("GCC unroll 16")
#endif

namespace irodori::neon {

void run_neon_f32(const Block & b);
void run_neon_f16(const Block & b);
void run_neon_bf16(const Block & b);
void run_neon_int8(const Block & b);
void dot_neon_int8(const int8_t * const * x, int n, const int8_t * w, int64_t in, int32_t * sums);
void run_neon_q8(const Block & b);

namespace {

constexpr int64_t kCols = 16;
enum class Weight { F32, F16, BF16, Q8 };

/** The first `cols` of 16 sums to y. */
inline void store_cols(float * y, const float32x4_t * v, int64_t cols) {
    if (cols == kCols) {
        UNROLL for (int c = 0; c < 4; c++) vst1q_f32(y + 4 * c, v[c]);
        return;
    }
    float t[kCols];
    UNROLL for (int c = 0; c < 4; c++) vst1q_f32(t + 4 * c, v[c]);
    std::memcpy(y, t, (size_t) cols * sizeof(float));
}

/** Input i of every row, lane L of its register, times the 16 channels' weights. */
template <Weight W, int L, int R> inline void step(const void * panel, int64_t i, const float32x4_t (&x)[R], float32x4_t (&acc)[R][4]) {
    UNROLL for (int c = 0; c < 4; c++) {
        float32x4_t w;
        if constexpr (W == Weight::F32) {
            w = vld1q_f32(static_cast<const float *>(panel) + i * kCols + 4 * c);
        } else {
            const uint16x4_t h = vld1_u16(static_cast<const uint16_t *>(panel) + i * kCols + 4 * c);
            w = W == Weight::F16 ? vcvt_f32_f16(vreinterpret_f16_u16(h)) : vreinterpretq_f32_u32(vshll_n_u16(h, 16));
        }
        UNROLL for (int r = 0; r < R; r++) acc[r][c] = vfmaq_laneq_f32(acc[r][c], w, x[r], L);
    }
}

template <Weight W, int R> void tile(const Block & b, int64_t r0, int64_t t) {
    const int64_t cols = b.cols - t * kCols < kCols ? b.cols - t * kCols : kCols;
    float32x4_t acc[R][4];
    UNROLL for (int r = 0; r < R; r++) {
        UNROLL for (int c = 0; c < 4; c++) acc[r][c] = vld1q_f32(b.bias + t * kCols + 4 * c);
    }
    for (int j = 0; j < b.terms; j++) {
        const float * x[R];
        UNROLL for (int r = 0; r < R; r++) x[r] = static_cast<const float *>(b.x[j][r0 + r]);
        if constexpr (W == Weight::Q8) {
            const Q8Panel * panel = static_cast<const Q8Panel *>(b.w[j]) + t * (b.in / 32);
            for (int64_t i0 = 0; i0 < b.in; i0 += 32, panel++) {
                float32x4_t d[4];
                UNROLL for (int c = 0; c < 4; c++) d[c] = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(panel->d + 4 * c)));
                for (int64_t i = 0; i < 32; i++) {
                    const int8x16_t q = vld1q_s8(panel->q[i]);
                    const int16x8_t lo = vmovl_s8(vget_low_s8(q)), hi = vmovl_s8(vget_high_s8(q));
                    float32x4_t w[4];
                    w[0] = vmulq_f32(d[0], vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))));
                    w[1] = vmulq_f32(d[1], vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))));
                    w[2] = vmulq_f32(d[2], vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))));
                    w[3] = vmulq_f32(d[3], vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))));
                    UNROLL for (int r = 0; r < R; r++) {
                        const float32x4_t v = vld1q_dup_f32(x[r] + i0 + i);
                        UNROLL for (int c = 0; c < 4; c++) acc[r][c] = vfmaq_f32(acc[r][c], w[c], v);
                    }
                }
            }
        } else {
            const void * panel = static_cast<const uint8_t *>(b.w[j]) + t * b.in * kCols * (W == Weight::F32 ? 4 : 2);
            int64_t i = 0;
            // Four inputs of a row stay in one register and are taken by element, as ld1r takes a product's place on
            // Apple's cores.
            for (; i + 4 <= b.in; i += 4) {
                float32x4_t v[R];
                UNROLL for (int r = 0; r < R; r++) v[r] = vld1q_f32(x[r] + i);
                step<W, 0>(panel, i, v, acc);
                step<W, 1>(panel, i + 1, v, acc);
                step<W, 2>(panel, i + 2, v, acc);
                step<W, 3>(panel, i + 3, v, acc);
            }
            for (; i < b.in; i++) {
                float32x4_t v[R];
                UNROLL for (int r = 0; r < R; r++) v[r] = vld1q_dup_f32(x[r] + i);
                step<W, 0>(panel, i, v, acc);
            }
        }
    }
    UNROLL for (int r = 0; r < R; r++) store_cols(b.y + (r0 + r) * b.y_stride + t * kCols, acc[r], cols);
}

template <Weight W> void run(const Block & b) {
    constexpr int64_t rows = 6;
    for (int64_t t = 0; t * kCols < b.cols; t++) {
        int64_t r = 0;
        for (; r + rows <= b.rows; r += rows) tile<W, rows>(b, r, t);
        switch (b.rows - r) {
            case 1: tile<W, 1>(b, r, t); break;
            case 2: tile<W, 2>(b, r, t); break;
            case 3: tile<W, 3>(b, r, t); break;
            case 4: tile<W, 4>(b, r, t); break;
            case 5: tile<W, 5>(b, r, t); break;
            default: break;
        }
    }
}

// Four inputs of 16 channels: the weights of inputs (0, 1) in w[0], w[1] and of (2, 3) in w[2], w[3], a channel's pair
// side by side. Two products of values within 127 fit 16 bits (32,258), so smull and smlal fill them before sadalp.
template <int R> void tile_int8(const Block & b, int j, int64_t r0, int64_t t) {
    const int64_t cols = b.cols - t * kCols < kCols ? b.cols - t * kCols : kCols, in = (b.in + 1) / 2 * 2;
    const int8_t * w = static_cast<const int8_t *>(b.w[j]) + t * in * kCols;
    int32x4_t acc[R][4];
    const int8_t * x[R];
    UNROLL for (int r = 0; r < R; r++) {
        x[r] = static_cast<const int8_t *>(b.x[j][r0 + r]);
        UNROLL for (int c = 0; c < 4; c++) acc[r][c] = vdupq_n_s32(0);
    }
    auto pair = [](const int8_t * p) { return vreinterpretq_s8_s16(vld1q_dup_s16(reinterpret_cast<const int16_t *>(p))); };
    int64_t i = 0;
    for (; i + 4 <= in; i += 4) {
        const int8x16_t w0 = vld1q_s8(w + i * kCols), w1 = vld1q_s8(w + i * kCols + 16);
        const int8x16_t w2 = vld1q_s8(w + i * kCols + 32), w3 = vld1q_s8(w + i * kCols + 48);
        UNROLL for (int r = 0; r < R; r++) {
            const int8x16_t p = pair(x[r] + i), q = pair(x[r] + i + 2);
            acc[r][0] = vpadalq_s16(acc[r][0], vmlal_s8(vmull_s8(vget_low_s8(w0), vget_low_s8(p)), vget_low_s8(w2), vget_low_s8(q)));
            acc[r][1] = vpadalq_s16(acc[r][1], vmlal_high_s8(vmull_high_s8(w0, p), w2, q));
            acc[r][2] = vpadalq_s16(acc[r][2], vmlal_s8(vmull_s8(vget_low_s8(w1), vget_low_s8(p)), vget_low_s8(w3), vget_low_s8(q)));
            acc[r][3] = vpadalq_s16(acc[r][3], vmlal_high_s8(vmull_high_s8(w1, p), w3, q));
        }
    }
    if (i < in) {
        const int8x16_t w0 = vld1q_s8(w + i * kCols), w1 = vld1q_s8(w + i * kCols + 16);
        UNROLL for (int r = 0; r < R; r++) {
            const int8x16_t p = pair(x[r] + i);
            acc[r][0] = vpadalq_s16(acc[r][0], vmull_s8(vget_low_s8(w0), vget_low_s8(p)));
            acc[r][1] = vpadalq_s16(acc[r][1], vmull_high_s8(w0, p));
            acc[r][2] = vpadalq_s16(acc[r][2], vmull_s8(vget_low_s8(w1), vget_low_s8(p)));
            acc[r][3] = vpadalq_s16(acc[r][3], vmull_high_s8(w1, p));
        }
    }
    UNROLL for (int r = 0; r < R; r++) {
        float * y = b.y + (r0 + r) * b.y_stride + t * kCols;
        float before[kCols] = {};
        const float * base = b.bias + t * kCols;
        if (j > 0) {
            base = y;
            if (cols < kCols) {
                std::memcpy(before, y, (size_t) cols * sizeof(float));
                base = before;
            }
        }
        float32x4_t v[4];
        UNROLL for (int c = 0; c < 4; c++) {
            const float32x4_t scale = vmulq_n_f32(vld1q_f32(b.w_scales[j] + t * kCols + 4 * c), b.x_scales[j][r0 + r]);
            v[c] = vfmaq_f32(vld1q_f32(base + 4 * c), vcvtq_f32_s32(acc[r][c]), scale);
        }
        store_cols(y, v, cols);
    }
}

}  // namespace

void run_neon_f32(const Block & b) { run<Weight::F32>(b); }
void run_neon_f16(const Block & b) { run<Weight::F16>(b); }
void run_neon_bf16(const Block & b) { run<Weight::BF16>(b); }
void run_neon_q8(const Block & b) { run<Weight::Q8>(b); }

void run_neon_int8(const Block & b) {
    // A tap's panel stays in the cache over the block's rows.
    for (int64_t t = 0; t * kCols < b.cols; t++) {
        for (int j = 0; j < b.terms; j++) {
            int64_t r = 0;
            for (; r + 4 <= b.rows; r += 4) tile_int8<4>(b, j, r, t);
            switch (b.rows - r) {
                case 1: tile_int8<1>(b, j, r, t); break;
                case 2: tile_int8<2>(b, j, r, t); break;
                case 3: tile_int8<3>(b, j, r, t); break;
                default: break;
            }
        }
    }
}

void dot_neon_int8(const int8_t * const * x, int n, const int8_t * w, int64_t in, int32_t * sums) {
    if (n == 4) {
        const int8_t * x0 = x[0], * x1 = x[1], * x2 = x[2], * x3 = x[3];
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        for (int64_t i = 0; i < in; i += 16) {
            const int8x16_t b = vld1q_s8(w + i);
            const int8x8_t bl = vget_low_s8(b);
            const int8x16_t v0 = vld1q_s8(x0 + i), v1 = vld1q_s8(x1 + i), v2 = vld1q_s8(x2 + i), v3 = vld1q_s8(x3 + i);
            a0 = vpadalq_s16(a0, vmlal_high_s8(vmull_s8(vget_low_s8(v0), bl), v0, b));
            a1 = vpadalq_s16(a1, vmlal_high_s8(vmull_s8(vget_low_s8(v1), bl), v1, b));
            a2 = vpadalq_s16(a2, vmlal_high_s8(vmull_s8(vget_low_s8(v2), bl), v2, b));
            a3 = vpadalq_s16(a3, vmlal_high_s8(vmull_s8(vget_low_s8(v3), bl), v3, b));
        }
        sums[0] = vaddvq_s32(a0);
        sums[1] = vaddvq_s32(a1);
        sums[2] = vaddvq_s32(a2);
        sums[3] = vaddvq_s32(a3);
        return;
    }
    for (int r = 0; r < n; r++) {
        int32x4_t acc = vdupq_n_s32(0);
        for (int64_t i = 0; i < in; i += 16) {
            const int8x16_t a = vld1q_s8(x[r] + i), b = vld1q_s8(w + i);
            acc = vpadalq_s16(acc, vmlal_high_s8(vmull_s8(vget_low_s8(a), vget_low_s8(b)), a, b));
        }
        sums[r] = vaddvq_s32(acc);
    }
}

}  // namespace irodori::neon
