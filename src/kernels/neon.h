#pragma once

// The element-wise work of the ARM sets, on ARMv8.0's Advanced SIMD alone, which every set shares: the sets part in
// their matrix products.

#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstring>

#include "kernels.h"
#include "numeric.h"

#if defined(__clang__)
#define UNROLL _Pragma("unroll")
#else
#define UNROLL _Pragma("GCC unroll 16")
#endif

namespace irodori::neon {

/** The first n values at p, zeros after them when n < 4. */
inline float32x4_t load(const float * p, int64_t n) {
    if (n >= 4) return vld1q_f32(p);
    float v[4] = {0, 0, 0, 0};
    for (int64_t i = 0; i < n; i++) v[i] = p[i];
    return vld1q_f32(v);
}

inline void store(float * p, float32x4_t v, int64_t n) {
    if (n >= 4) return vst1q_f32(p, v);
    float t[4];
    vst1q_f32(t, v);
    for (int64_t i = 0; i < n; i++) p[i] = t[i];
}

/** v with the lanes from n on zero. */
inline float32x4_t first_lanes(float32x4_t v, int64_t n) {
    if (n >= 4) return v;
    static const uint32_t mask[8] = {~0u, ~0u, ~0u, ~0u, 0, 0, 0, 0};
    return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(v), vld1q_u32(mask + 4 - n)));
}

inline float32x4_t set(float v) { return vdupq_n_f32(v); }

inline float rms_scale(const float * x, int64_t n, float eps) {
    float64x2_t s[4];
    for (auto & v : s) v = vdupq_n_f64(0);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const float32x4_t a = vld1q_f32(x + i), b = vld1q_f32(x + i + 4);
        const float64x2_t a0 = vcvt_f64_f32(vget_low_f32(a)), a1 = vcvt_high_f64_f32(a);
        const float64x2_t b0 = vcvt_f64_f32(vget_low_f32(b)), b1 = vcvt_high_f64_f32(b);
        s[0] = vfmaq_f64(s[0], a0, a0);
        s[1] = vfmaq_f64(s[1], a1, a1);
        s[2] = vfmaq_f64(s[2], b0, b0);
        s[3] = vfmaq_f64(s[3], b1, b1);
    }
    double sum = vaddvq_f64(vaddq_f64(vaddq_f64(s[0], s[1]), vaddq_f64(s[2], s[3])));
    for (; i < n; i++) sum += (double) x[i] * x[i];
    return 1.0f / std::sqrt((float) (sum / (double) n) + eps);
}

// e^x to within a few ulp: 2^n times e^r for r = x - n ln 2 in two parts, by the polynomial of Cephes's expf. The clamp
// keeps 2^n e^r a normal number, so that n is added to its exponent's bits.
inline float32x4_t exp_ps(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, set(-87.3f)), set(88.7f));
    const float32x4_t n = vrndnq_f32(vmulq_f32(x, set(1.44269504088896341f)));
    float32x4_t r = vfmsq_f32(x, n, set(0.693359375f));
    r = vfmsq_f32(r, n, set(-2.12194440e-4f));
    float32x4_t p = vfmaq_f32(set(1.3981999507e-3f), set(1.9875691500e-4f), r);
    p = vfmaq_f32(set(8.3334519073e-3f), p, r);
    p = vfmaq_f32(set(4.1665795894e-2f), p, r);
    p = vfmaq_f32(set(1.6666665459e-1f), p, r);
    p = vfmaq_f32(set(5.0000001201e-1f), p, r);
    p = vfmaq_f32(vaddq_f32(r, set(1.0f)), p, vmulq_f32(r, r));
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vcvtq_s32_f32(n), 23)));
}

inline float32x4_t sigmoid_ps(float32x4_t x) {
    const float32x4_t one = set(1.0f);
    return vdivq_f32(one, vaddq_f32(one, exp_ps(vnegq_f32(x))));
}

// (1 - exp(-2|x|)) / (1 + exp(-2|x|)) for |x| >= 0.5, where nothing cancels, and the odd Taylor polynomial of degree 15
// below it, as the AVX-512 set has it. A NaN stays a NaN, which exp_ps's clamp would turn into 1.
inline float32x4_t tanh_ps(float32x4_t x) {
    const float32x4_t ax = vabsq_f32(x), one = set(1.0f);
    const float32x4_t e = exp_ps(vmulq_f32(set(-2.0f), ax));
    const float32x4_t hi = vdivq_f32(vsubq_f32(one, e), vaddq_f32(one, e));
    const float32x4_t x2 = vmulq_f32(ax, ax);
    float32x4_t p = vfmaq_f32(set(-1382.0f / 155925.0f), x2, set(21844.0f / 6081075.0f));
    p = vfmaq_f32(set(62.0f / 2835.0f), p, x2);
    p = vfmaq_f32(set(-17.0f / 315.0f), p, x2);
    p = vfmaq_f32(set(2.0f / 15.0f), p, x2);
    p = vfmaq_f32(set(-1.0f / 3.0f), p, x2);
    const float32x4_t lo = vfmaq_f32(ax, vmulq_f32(p, x2), ax);
    const float32x4_t mag = vbslq_f32(vcltq_f32(ax, set(0.5f)), lo, hi);
    const float32x4_t y = vbslq_f32(vdupq_n_u32(0x80000000u), x, mag);
    return vbslq_f32(vceqq_f32(x, x), y, x);
}

// sin^2 x for |x| below about 1e4: x - k pi = r in three parts, |r| <= pi/2, where sin^2 r is the same, then sin r by an
// odd polynomial of degree 9, fitted there to within 2e-8, squared. Reducing by pi rather than pi/2 spares the
// choice between sin^2 and cos^2, three instructions of the fifteen.
inline float32x4_t sin2_ps(float32x4_t x) {
    const float32x4_t k = vrndnq_f32(vmulq_f32(x, set(0.31830988618379067f)));
    float32x4_t r = vfmsq_f32(x, k, set(3.140625f));
    r = vfmsq_f32(r, k, set(9.67502593994140625e-4f));
    r = vfmsq_f32(r, k, set(1.509957990978376432e-7f));
    const float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t p = vfmaq_f32(set(-1.98066147e-4f), r2, set(2.60005459e-6f));
    p = vfmaq_f32(set(8.33301712e-3f), p, r2);
    p = vfmaq_f32(set(-1.66666567e-1f), p, r2);
    const float32x4_t s = vfmaq_f32(r, vmulq_f32(p, r2), r);
    return vmulq_f32(s, s);
}

/** The snake of v, channels i to i + 3 of which the first n are there. */
inline float32x4_t snake_ps(float32x4_t v, const Snake & s, int64_t i, int64_t n) {
    return vfmaq_f32(v, sin2_ps(vmulq_f32(v, load(s.alpha + i, n))), load(s.inv_alpha + i, n));
}

/** y[c] = the snake of x[c]; y may be x. */
inline void snake_row(const float * x, float * y, int64_t c, const Snake & s) {
    const float * alpha = s.alpha, * inv_alpha = s.inv_alpha;
    int64_t i = 0;
    for (; i + 16 <= c; i += 16) {
        float32x4_t v[4];
        UNROLL for (int j = 0; j < 4; j++) {
            const float32x4_t xv = vld1q_f32(x + i + 4 * j);
            v[j] = vfmaq_f32(xv, sin2_ps(vmulq_f32(xv, vld1q_f32(alpha + i + 4 * j))), vld1q_f32(inv_alpha + i + 4 * j));
        }
        UNROLL for (int j = 0; j < 4; j++) vst1q_f32(y + i + 4 * j, v[j]);
    }
    for (; i < c; i += 4) store(y + i, snake_ps(load(x + i, c - i), s, i, c - i), c - i);
}

/** float32 rounded to BF16 as numeric.h's bf16_bits rounds it, left in the upper half of its 32 bits. */
inline uint32x4_t bf16_round(float32x4_t v) {
    const uint32x4_t u = vreinterpretq_u32_f32(v), high = vdupq_n_u32(0xffff0000u);
    const uint32x4_t odd = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1));
    const uint32x4_t rounded = vaddq_u32(vaddq_u32(u, vdupq_n_u32(0x7fffu)), odd);
    const uint32x4_t exponent = vandq_u32(u, vdupq_n_u32(0x7f800000u));
    const uint32x4_t nan = vmvnq_u32(vceqq_f32(v, v));
    uint32x4_t y = vbslq_u32(vceqq_u32(exponent, vdupq_n_u32(0)), vandq_u32(u, vdupq_n_u32(0x80000000u)), rounded);
    y = vbslq_u32(nan, vorrq_u32(u, vdupq_n_u32(0x400000u)), y);
    return vandq_u32(y, high);
}

/** The forms a product takes its input in: float32 as it is; BF16, its values in 16 bits or kept in float32; int8. */
enum class Form { F32, BF16, BF16Wide, Int8 };

/** The values a row of `in` takes in its form: int8 and BF16 rows are padded with zeros to whole instructions. */
inline int64_t padded(Form form, int64_t in) {
    switch (form) {
        case Form::F32:
        case Form::BF16Wide: return in;
        case Form::BF16: return (in + 7) / 8 * 8;
        case Form::Int8: return (in + kBlock - 1) / kBlock * kBlock;
    }
    return in;
}

inline int64_t row_bytes(Form form, int64_t in) { return padded(form, in) * (form == Form::Int8 ? 1 : form == Form::BF16 ? 2 : 4); }

/** quantize()'s second half: n values whose largest magnitude is m as int8, zeros to the padded length; gives the scale. */
inline float quantize_row(const float * v, int64_t n, float m, int8_t * q) {
    const float32x4_t inverse = set(m > 0 ? 127.0f / m : 0.0f);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        int32x4_t r[4];
        UNROLL for (int j = 0; j < 4; j++) r[j] = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(v + i + 4 * j), inverse));
        vst1q_s8(q + i, vcombine_s8(vmovn_s16(vcombine_s16(vmovn_s32(r[0]), vmovn_s32(r[1]))),
                                    vmovn_s16(vcombine_s16(vmovn_s32(r[2]), vmovn_s32(r[3])))));
    }
    for (; i < n; i++) q[i] = (int8_t) vgetq_lane_s32(vcvtnq_s32_f32(vmulq_f32(set(v[i]), inverse)), 0);
    for (; i < padded(Form::Int8, n); i++) q[i] = 0;
    return m / 127.0f;
}

/**
 * A row of a product's input in its form, by numeric.h's rounding, so that the plain kernels multiply the same values.
 * value(i, n) gives values i to i + 3, zeros past the first n; int8 writes them to tmp [in] while finding the largest
 * magnitude, unless `direct` already holds them.
 */
template <class Value>
inline void round_values(Form form, int64_t in, const Value & value, const float * direct, float * tmp, void * out, float * scale) {
    if (form == Form::F32) {
        float * y = static_cast<float *>(out);
        int64_t i = 0;
        for (; i + 16 <= in; i += 16) {
            float32x4_t v[4];
            UNROLL for (int j = 0; j < 4; j++) v[j] = value(i + 4 * j, 4);
            UNROLL for (int j = 0; j < 4; j++) vst1q_f32(y + i + 4 * j, v[j]);
        }
        for (; i < in; i += 4) store(y + i, value(i, in - i), in - i);
        return;
    }
    if (form == Form::BF16Wide) {
        float * y = static_cast<float *>(out);
        int64_t i = 0;
        for (; i + 16 <= in; i += 16) {
            float32x4_t v[4];
            UNROLL for (int j = 0; j < 4; j++) v[j] = value(i + 4 * j, 4);
            UNROLL for (int j = 0; j < 4; j++) vst1q_f32(y + i + 4 * j, vreinterpretq_f32_u32(bf16_round(v[j])));
        }
        for (; i < in; i += 4) store(y + i, vreinterpretq_f32_u32(bf16_round(value(i, in - i))), in - i);
        return;
    }
    if (form == Form::BF16) {
        uint16_t * y = static_cast<uint16_t *>(out);
        int64_t i = 0;
        for (; i + 16 <= in; i += 16) {
            float32x4_t v[4];
            UNROLL for (int j = 0; j < 4; j++) v[j] = value(i + 4 * j, 4);
            UNROLL for (int j = 0; j < 4; j++) vst1_u16(y + i + 4 * j, vshrn_n_u32(bf16_round(v[j]), 16));
        }
        for (; i < in; i += 4) vst1_u16(y + i, vshrn_n_u32(bf16_round(value(i, in - i)), 16));
        for (int64_t j = (in + 3) / 4 * 4; j < padded(form, in); j++) y[j] = 0;
        return;
    }
    float32x4_t most[4];
    for (auto & v : most) v = vdupq_n_f32(0);
    int64_t i = 0;
    for (; i + 16 <= in; i += 16) {
        // Compute all four vectors before storing to tmp so alias analysis does not serialize value() (e.g. snake_ps).
        float32x4_t v[4];
        UNROLL for (int j = 0; j < 4; j++) v[j] = value(i + 4 * j, 4);
        if (!direct) {
            UNROLL for (int j = 0; j < 4; j++) vst1q_f32(tmp + i + 4 * j, v[j]);
        }
        UNROLL for (int j = 0; j < 4; j++) most[j] = vmaxq_f32(most[j], vabsq_f32(v[j]));
    }
    for (; i < in; i += 4) {
        const float32x4_t v = value(i, in - i);
        if (!direct) store(tmp + i, v, in - i);
        most[0] = vmaxq_f32(most[0], vabsq_f32(v));
    }
    const float m = vmaxvq_f32(vmaxq_f32(vmaxq_f32(most[0], most[1]), vmaxq_f32(most[2], most[3])));
    *scale = quantize_row(direct ? direct : tmp, in, m, static_cast<int8_t *>(out));
}

inline void round_row(Form form, int64_t in, const float * x, void * out, float * scale) {
    round_values(form, in, [&](int64_t i, int64_t n) { return load(x + i, n); }, x, nullptr, out, scale);
}

/** snake_row() and then round_row() of one row. */
inline void snake_round_row(Form form, int64_t in, const float * x, const Snake & s, float * tmp, void * out, float * scale) {
    round_values(form, in, [&](int64_t i, int64_t n) { return snake_ps(load(x + i, n), s, i, n); }, nullptr, tmp, out, scale);
}

/** y = x + a, and the next unit's input rounded from the snake of y. */
inline void add_snake_round_row(Form form, int64_t in, const float * x, const float * a, float * y, const Snake & s, float * tmp,
                                void * out, float * scale) {
    round_values(form, in, [&](int64_t i, int64_t n) {
        const float32x4_t v = vaddq_f32(load(x + i, n), load(a + i, n));
        store(y + i, v, n);
        return snake_ps(v, s, i, n);
    }, nullptr, tmp, out, scale);
}

/** Values i to i + 3 of a row normalized by `norm` and modulated. */
inline float32x4_t modulate_ps(const float * x, float norm, const RmsModulate & m, int64_t i, int64_t n) {
    return vfmaq_f32(load(m.shift + i, n), vmulq_f32(load(x + i, n), set(norm)), vaddq_f32(load(m.scale + i, n), set(1.0f)));
}

/** RMSNorm and modulation of one row, then round_row(). */
inline void modulate_round_row(Form form, int64_t in, const float * x, const RmsModulate & m, float * tmp, void * out, float * scale) {
    const float norm = rms_scale(x, in, m.eps);
    round_values(form, in, [&](int64_t i, int64_t n) { return modulate_ps(x, norm, m, i, n); }, nullptr, tmp, out, scale);
}

}  // namespace irodori::neon
