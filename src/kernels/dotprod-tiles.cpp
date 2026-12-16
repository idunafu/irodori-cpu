// The int8 tile of the dotprod set (Cortex-A76, Neoverse N1, Apple M1): sdot sums four inputs of a channel at once, 6
// output rows by 16 channels, 24 accumulators beside four weight vectors and a broadcast input.

#include <arm_neon.h>

#include "neon-block.h"

#if defined(__clang__)
#define UNROLL _Pragma("unroll")
#else
#define UNROLL _Pragma("GCC unroll 16")
#endif

namespace irodori::neon {

void run_dotprod_int8(const Block & b);
void dot_dotprod_int8(const int8_t * const * x, int n, const int8_t * w, int64_t in, int32_t * sums);

namespace {

constexpr int64_t kRows = 6, kCols = 16;

/** Four inputs of every row, those of lane L of its register. */
template <int L, int R> inline void step(const int8_t * w, const int8x16_t (&x)[R], int32x4_t (&acc)[R][4]) {
    UNROLL for (int c = 0; c < 4; c++) {
        const int8x16_t wv = vld1q_s8(w + 16 * c);
        UNROLL for (int r = 0; r < R; r++) acc[r][c] = vdotq_laneq_s32(acc[r][c], wv, x[r], L);
    }
}

template <int R> void tile(const Block & b, int j, int64_t r0, int64_t t) {
    const int64_t cols = b.cols - t * kCols < kCols ? b.cols - t * kCols : kCols, in = (b.in + 3) / 4 * 4;
    const int8_t * w = static_cast<const int8_t *>(b.w[j]) + t * in * kCols;
    const int8_t * x[R];
    int32x4_t acc[R][4];
    UNROLL for (int r = 0; r < R; r++) {
        x[r] = static_cast<const int8_t *>(b.x[j][r0 + r]);
        UNROLL for (int c = 0; c < 4; c++) acc[r][c] = vdupq_n_s32(0);
    }
    int64_t i = 0;
    // A row's 16 inputs stay in one register and are taken by element: on an Apple M5 ld1r takes a product's place, and
    // the tile ran at 411 G operations a second on one core with it (2026-12-16).
    for (; i + 16 <= in; i += 16) {
        int8x16_t four[R];
        UNROLL for (int r = 0; r < R; r++) four[r] = vld1q_s8(x[r] + i);
        step<0>(w + i * kCols, four, acc);
        step<1>(w + (i + 4) * kCols, four, acc);
        step<2>(w + (i + 8) * kCols, four, acc);
        step<3>(w + (i + 12) * kCols, four, acc);
    }
    for (; i < in; i += 4) {
        int8x16_t four[R];
        UNROLL for (int r = 0; r < R; r++) four[r] = vreinterpretq_s8_s32(vld1q_dup_s32(reinterpret_cast<const int32_t *>(x[r] + i)));
        step<0>(w + i * kCols, four, acc);
    }
    UNROLL for (int r = 0; r < R; r++) {
        float * y = b.y + (r0 + r) * b.y_stride + t * kCols;
        float part[kCols];
        const float * base = b.bias + t * kCols;
        if (j > 0) {
            base = y;
            if (cols < kCols) {
                for (int64_t c = 0; c < kCols; c++) part[c] = c < cols ? y[c] : 0.0f;
                base = part;
            }
        }
        float * to = cols < kCols ? part : y;
        UNROLL for (int c = 0; c < 4; c++) {
            const float32x4_t scale = vmulq_n_f32(vld1q_f32(b.w_scales[j] + t * kCols + 4 * c), b.x_scales[j][r0 + r]);
            vst1q_f32(to + 4 * c, vfmaq_f32(vld1q_f32(base + 4 * c), vcvtq_f32_s32(acc[r][c]), scale));
        }
        if (cols < kCols) {
            for (int64_t c = 0; c < cols; c++) y[c] = part[c];
        }
    }
}

}  // namespace

void run_dotprod_int8(const Block & b) {
    // A tap's panel stays in the cache over the block's rows.
    for (int64_t t = 0; t * kCols < b.cols; t++) {
        for (int j = 0; j < b.terms; j++) {
            int64_t r = 0;
            for (; r + kRows <= b.rows; r += kRows) tile<kRows>(b, j, r, t);
            switch (b.rows - r) {
                case 1: tile<1>(b, j, r, t); break;
                case 2: tile<2>(b, j, r, t); break;
                case 3: tile<3>(b, j, r, t); break;
                case 4: tile<4>(b, j, r, t); break;
                case 5: tile<5>(b, j, r, t); break;
                default: break;
            }
        }
    }
}

void dot_dotprod_int8(const int8_t * const * x, int n, const int8_t * w, int64_t in, int32_t * sums) {
    if (n == 4) {
        const int8_t * x0 = x[0], * x1 = x[1], * x2 = x[2], * x3 = x[3];
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        int32x4_t b0 = vdupq_n_s32(0), b1 = vdupq_n_s32(0), b2 = vdupq_n_s32(0), b3 = vdupq_n_s32(0);
        int64_t i = 0;
        for (; i + 32 <= in; i += 32) {
            const int8x16_t w0 = vld1q_s8(w + i), w1 = vld1q_s8(w + i + 16);
            a0 = vdotq_s32(a0, vld1q_s8(x0 + i), w0);
            a1 = vdotq_s32(a1, vld1q_s8(x1 + i), w0);
            a2 = vdotq_s32(a2, vld1q_s8(x2 + i), w0);
            a3 = vdotq_s32(a3, vld1q_s8(x3 + i), w0);
            b0 = vdotq_s32(b0, vld1q_s8(x0 + i + 16), w1);
            b1 = vdotq_s32(b1, vld1q_s8(x1 + i + 16), w1);
            b2 = vdotq_s32(b2, vld1q_s8(x2 + i + 16), w1);
            b3 = vdotq_s32(b3, vld1q_s8(x3 + i + 16), w1);
        }
        for (; i < in; i += 16) {
            const int8x16_t w0 = vld1q_s8(w + i);
            a0 = vdotq_s32(a0, vld1q_s8(x0 + i), w0);
            a1 = vdotq_s32(a1, vld1q_s8(x1 + i), w0);
            a2 = vdotq_s32(a2, vld1q_s8(x2 + i), w0);
            a3 = vdotq_s32(a3, vld1q_s8(x3 + i), w0);
        }
        sums[0] = vaddvq_s32(vaddq_s32(a0, b0));
        sums[1] = vaddvq_s32(vaddq_s32(a1, b1));
        sums[2] = vaddvq_s32(vaddq_s32(a2, b2));
        sums[3] = vaddvq_s32(vaddq_s32(a3, b3));
        return;
    }
    for (int r = 0; r < n; r++) {
        const int8_t * xr = x[r];
        int32x4_t a = vdupq_n_s32(0), b = vdupq_n_s32(0);
        int64_t i = 0;
        for (; i + 32 <= in; i += 32) {
            a = vdotq_s32(a, vld1q_s8(xr + i), vld1q_s8(w + i));
            b = vdotq_s32(b, vld1q_s8(xr + i + 16), vld1q_s8(w + i + 16));
        }
        for (; i < in; i += 16) a = vdotq_s32(a, vld1q_s8(xr + i), vld1q_s8(w + i));
        sums[r] = vaddvq_s32(vaddq_s32(a, b));
    }
}

}  // namespace irodori::neon
