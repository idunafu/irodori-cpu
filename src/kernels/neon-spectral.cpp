// The ARM sets' side of the codec's residual convolutions through 32-point DFTs (spectral.h): the convolution alone,
// and the residual unit built on it.

#include <cstring>
#include <stdexcept>

#include "neon-products.h"
#include "spectral.h"

#if defined(__clang__)
#define SPECTRAL_NO_UNROLL _Pragma("clang loop unroll(disable)")
#else
#define SPECTRAL_NO_UNROLL _Pragma("GCC unroll 1")
#endif

namespace irodori::neon {

namespace {

// Blocks go through their products in groups, so that each bin's weights are read once for them, and a group takes
// blocks of several phases, so that its tiles are full: 16 blocks are 32 rows of a complex bin, a tile of the sme set, and
// 18 are 36, tiles of 6 rows. When total blocks are fewer than one full group per thread, shrink the group (keeping
// complex bins a multiple of the tile's rows) so every thread gets work.
inline int64_t group_blocks(const Layout & l, int64_t total) {
    const int64_t max_size = l.rows == 6 ? 18 : 16;
    const int64_t want = in_parallel() ? 1 : std::max<int64_t>(1, threads());
    if (total >= want * max_size) return max_size;
    const int64_t step = l.rows == 6 ? 3 : l.rows == 4 ? 2 : 8;
    const int64_t target = (total + want - 1) / want;
    return std::min<int64_t>(max_size, std::max<int64_t>(step, (target + step - 1) / step * step));
}

inline int64_t total_blocks(const spectral::Blocks & blocks, int64_t dilation) {
    int64_t total = 0;
    for (int64_t p = 0; p < dilation; p++) total += (blocks.frames(p) + spectral::kStep - 1) / spectral::kStep;
    return total;
}

/** Blocks one after the other in a phase: its outputs s0 to s1, s0 a multiple of spectral::kStep. */
struct Piece {
    int64_t phase, s0, s1;
};

/** All blocks of `dilation` phases as pieces; group g has the pieces first[g] to first[g + 1]. */
struct Groups {
    std::vector<Piece> pieces;
    std::vector<size_t> first;

    Groups(const spectral::Blocks & blocks, int64_t dilation, int64_t size) {
        int64_t room = 0;
        for (int64_t p = 0; p < dilation; p++) {
            for (int64_t s0 = 0, frames = blocks.frames(p); s0 < frames;) {
                if (room == 0) {
                    first.push_back(pieces.size());
                    room = size;
                }
                const int64_t s1 = std::min(frames, s0 + room * spectral::kStep);
                pieces.push_back({p, s0, s1});
                room -= (s1 - s0 + spectral::kStep - 1) / spectral::kStep;
                s0 = s1;
            }
        }
        first.push_back(pieces.size());
    }
    int64_t size() const { return (int64_t) first.size() - 1; }
};
// Floats between two bins' sums. Without them the 17 bins that a transform reads lie multiples of 8 KB apart at 192
// channels or more, on a few sets of a cache.
constexpr int64_t kSkew = 64;

thread_local Scratch<float> t_spec_local, t_spec_scales, t_spec_y, t_spec_h, t_spec_a, t_spec_tmp, t_spec_buf;
thread_local Scratch<uint8_t> t_spec_rows, t_spec_rows2;
thread_local std::vector<float> t_spec_zeros;

using V = float32x4_t;
inline V add(V a, V b) { return vaddq_f32(a, b); }
inline V sub(V a, V b) { return vsubq_f32(a, b); }
// Bit-exact complex rotation matching spectral::Fft (fma(br, wr, -(bi * wi)) == fma(br, wr, bi * (-wi))).
inline V cmul_re(V br, V bi, float wr, float nwi) { return vfmaq_n_f32(vmulq_n_f32(bi, nwi), br, wr); }
inline V cmul_im(V br, V bi, float wr, float wi) { return vfmaq_n_f32(vmulq_n_f32(bi, wr), br, wi); }
inline V snake_vec(V v, V alpha, V inv_alpha) { return vfmaq_f32(v, sin2_ps(vmulq_f32(v, alpha)), inv_alpha); }

// 8-point complex DFT in place (stages Len=2, 4, 8 of spectral::Fft::complex16), matching its rounding bit for bit
// while fitting in 16 NEON registers so the two halves of the 16-point transform stay independent until stage 4.
template <bool Inverse> SPECTRAL_INLINE void dft8(V * re, V * im, const spectral::Twiddles & t) {
    SPECTRAL_UNROLL for (int i = 0; i < 8; i += 2) {
        const V ar = re[i], ai = im[i], br = re[i + 1], bi = im[i + 1];
        re[i] = add(ar, br);
        im[i] = add(ai, bi);
        re[i + 1] = sub(ar, br);
        im[i + 1] = sub(ai, bi);
    }
    SPECTRAL_UNROLL for (int i = 0; i < 8; i += 4) {
        {
            const V ar = re[i], ai = im[i], br = re[i + 2], bi = im[i + 2];
            re[i] = add(ar, br);
            im[i] = add(ai, bi);
            re[i + 2] = sub(ar, br);
            im[i + 2] = sub(ai, bi);
        }
        {
            const V ar = re[i + 1], ai = im[i + 1], br = re[i + 3], bi = im[i + 3];
            if constexpr (Inverse) {
                re[i + 1] = sub(ar, bi);
                im[i + 1] = add(ai, br);
                re[i + 3] = add(ar, bi);
                im[i + 3] = sub(ai, br);
            } else {
                re[i + 1] = add(ar, bi);
                im[i + 1] = sub(ai, br);
                re[i + 3] = sub(ar, bi);
                im[i + 3] = add(ai, br);
            }
        }
    }
    {
        const V ar = re[0], ai = im[0], br = re[4], bi = im[4];
        re[0] = add(ar, br);
        im[0] = add(ai, bi);
        re[4] = sub(ar, br);
        im[4] = sub(ai, bi);
    }
    {
        const V ar = re[1], ai = im[1], br = re[5], bi = im[5];
        const float wr = t.qr[2], wi = Inverse ? -t.qi[2] : t.qi[2];
        const V vr = cmul_re(br, bi, wr, -wi);
        const V vi = cmul_im(br, bi, wr, wi);
        re[1] = add(ar, vr);
        im[1] = add(ai, vi);
        re[5] = sub(ar, vr);
        im[5] = sub(ai, vi);
    }
    {
        const V ar = re[2], ai = im[2], br = re[6], bi = im[6];
        if constexpr (Inverse) {
            re[2] = sub(ar, bi);
            im[2] = add(ai, br);
            re[6] = add(ar, bi);
            im[6] = sub(ai, br);
        } else {
            re[2] = add(ar, bi);
            im[2] = sub(ai, br);
            re[6] = sub(ar, bi);
            im[6] = add(ai, br);
        }
    }
    {
        const V ar = re[3], ai = im[3], br = re[7], bi = im[7];
        const float wr = t.qr[6], wi = Inverse ? -t.qi[6] : t.qi[6];
        const V vr = cmul_re(br, bi, wr, -wi);
        const V vi = cmul_im(br, bi, wr, wi);
        re[3] = add(ar, vr);
        im[3] = add(ai, vi);
        re[7] = sub(ar, vr);
        im[7] = sub(ai, vi);
    }
}

/**
 * A bin's input rows of a block in their form from its values v: a real bin's one row of c; a complex bin's [Ur, Ui]
 * rounded once into [Ur, -Ui] and [Ui, Ur], `bytes` apart, in a single pass. Negating a rounded value flips its sign,
 * which rounding the negated value gives too, int8's |q| being at most 127.
 */
void store_rows(Form f, const float * v, bool complex, int64_t c, uint8_t * r0, int64_t bytes, float * scale) {
    if (!complex) {
        round_row(f, c, v, r0, scale);
        return;
    }
    uint8_t * r1 = r0 + bytes;
    if (f == Form::Int8) {
        float32x4_t most[4] = {set(0), set(0), set(0), set(0)};
        for (int64_t i = 0; i < 2 * c; i += 16) {
            UNROLL for (int j = 0; j < 4; j++) most[j] = vmaxq_f32(most[j], vabsq_f32(vld1q_f32(v + i + 4 * j)));
        }
        const float m = vmaxvq_f32(vmaxq_f32(vmaxq_f32(most[0], most[1]), vmaxq_f32(most[2], most[3])));
        const float s = m / 127.0f;
        scale[0] = s;
        scale[1] = s;
        const float32x4_t inv = set(m > 0 ? 127.0f / m : 0.0f);
        int8_t * q0 = reinterpret_cast<int8_t *>(r0), * q1 = reinterpret_cast<int8_t *>(r1);
        for (int64_t i = 0; i < c; i += 16) {
            int32x4_t rr[4], ri[4];
            UNROLL for (int j = 0; j < 4; j++) rr[j] = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(v + i + 4 * j), inv));
            UNROLL for (int j = 0; j < 4; j++) ri[j] = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(v + c + i + 4 * j), inv));
            const int8x16_t re = vcombine_s8(vmovn_s16(vcombine_s16(vmovn_s32(rr[0]), vmovn_s32(rr[1]))),
                                             vmovn_s16(vcombine_s16(vmovn_s32(rr[2]), vmovn_s32(rr[3]))));
            const int8x16_t im = vcombine_s8(vmovn_s16(vcombine_s16(vmovn_s32(ri[0]), vmovn_s32(ri[1]))),
                                             vmovn_s16(vcombine_s16(vmovn_s32(ri[2]), vmovn_s32(ri[3]))));
            vst1q_s8(q0 + i, re);
            vst1q_s8(q0 + c + i, vnegq_s8(im));
            vst1q_s8(q1 + i, im);
            vst1q_s8(q1 + c + i, re);
        }
        if (bytes > 2 * c) {
            std::memset(q0 + 2 * c, 0, (size_t) (bytes - 2 * c));
            std::memset(q1 + 2 * c, 0, (size_t) (bytes - 2 * c));
        }
        return;
    }
    if (f == Form::BF16) {
        const uint16x8_t sign = vdupq_n_u16(0x8000);
        uint16_t * b0 = reinterpret_cast<uint16_t *>(r0), * b1 = reinterpret_cast<uint16_t *>(r1);
        for (int64_t i = 0; i < c; i += 8) {
            const uint16x8_t re = vcombine_u16(vshrn_n_u32(bf16_round(vld1q_f32(v + i)), 16),
                                               vshrn_n_u32(bf16_round(vld1q_f32(v + i + 4)), 16));
            const uint16x8_t im = vcombine_u16(vshrn_n_u32(bf16_round(vld1q_f32(v + c + i)), 16),
                                               vshrn_n_u32(bf16_round(vld1q_f32(v + c + i + 4)), 16));
            vst1q_u16(b0 + i, re);
            vst1q_u16(b0 + c + i, veorq_u16(im, sign));
            vst1q_u16(b1 + i, im);
            vst1q_u16(b1 + c + i, re);
        }
        return;
    }
    float * f0 = reinterpret_cast<float *>(r0), * f1 = reinterpret_cast<float *>(r1);
    if (f == Form::BF16Wide) {
        for (int64_t i = 0; i < c; i += 4) {
            const float32x4_t re = vreinterpretq_f32_u32(bf16_round(vld1q_f32(v + i)));
            const float32x4_t im = vreinterpretq_f32_u32(bf16_round(vld1q_f32(v + c + i)));
            vst1q_f32(f0 + i, re);
            vst1q_f32(f0 + c + i, vnegq_f32(im));
            vst1q_f32(f1 + i, im);
            vst1q_f32(f1 + c + i, re);
        }
        return;
    }
    for (int64_t i = 0; i < c; i += 4) {
        const float32x4_t re = vld1q_f32(v + i), im = vld1q_f32(v + c + i);
        vst1q_f32(f0 + i, re);
        vst1q_f32(f0 + c + i, vnegq_f32(im));
        vst1q_f32(f1 + i, im);
        vst1q_f32(f1 + c + i, re);
    }
}

[[gnu::noinline]] void forward_from_buf(const float * buf, int64_t c, float * local, const spectral::Twiddles & t) {
    using namespace spectral;
    constexpr int br0[8] = {0, 8, 4, 12, 2, 10, 6, 14};
    constexpr int br1[8] = {1, 9, 5, 13, 3, 11, 7, 15};
    for (int64_t g = 0; g < c; g += 4) {
        V h0r[8], h0i[8], h1r[8], h1i[8];
        SPECTRAL_UNROLL for (int k = 0; k < 8; k++) {
            const int r = br0[k];
            h0r[k] = vld1q_f32(buf + (2 * r) * c + g);
            h0i[k] = vld1q_f32(buf + (2 * r + 1) * c + g);
        }
        dft8<false>(h0r, h0i, t);
        SPECTRAL_UNROLL for (int k = 0; k < 8; k++) {
            const int r = br1[k];
            h1r[k] = vld1q_f32(buf + (2 * r) * c + g);
            h1i[k] = vld1q_f32(buf + (2 * r + 1) * c + g);
        }
        dft8<false>(h1r, h1i, t);

        auto store_bin = [&](int b, V ur, V ui) {
            vst1q_f32(local + b * 2 * c + g, ur);
            vst1q_f32(local + b * 2 * c + c + g, ui);
        };
        {
            const V z0r = add(h0r[0], h1r[0]), z0i = add(h0i[0], h1i[0]);
            const V z8r = sub(h0r[0], h1r[0]), z8i = sub(h0i[0], h1i[0]);
            vst1q_f32(local + g, add(z0r, z0i));
            vst1q_f32(local + kHalf * 2 * c + g, sub(z0r, z0i));
            const V er = add(z8r, z8r), ei = sub(z8i, z8i);
            const V odr = add(z8i, z8i), odi = sub(z8r, z8r);
            store_bin(8, add(er, odi), sub(ei, odr));
        }
        {
            const V ar = add(h0r[4], h1i[4]), ai = sub(h0i[4], h1r[4]);
            const V br = sub(h0r[4], h1i[4]), bi = add(h0i[4], h1r[4]);
            const V er = add(ar, br), ei = sub(ai, bi);
            const V odr = add(ai, bi), odi = sub(br, ar);
            const V pr = cmul_re(odr, odi, t.wr[4], -t.wi[4]);
            const V pi = cmul_im(odr, odi, t.wr[4], t.wi[4]);
            store_bin(4, add(er, pr), add(ei, pi));
            store_bin(12, sub(er, pr), sub(pi, ei));
        }
        auto pair_stage4 = [&](int j, V & zjr, V & zji, V & zj8r, V & zj8i) {
            const V vr = cmul_re(h1r[j], h1i[j], t.qr[j], -t.qi[j]);
            const V vi = cmul_im(h1r[j], h1i[j], t.qr[j], t.qi[j]);
            zjr = add(h0r[j], vr);
            zji = add(h0i[j], vi);
            zj8r = sub(h0r[j], vr);
            zj8i = sub(h0i[j], vi);
        };
        auto post_pair = [&](int k, V ar, V ai, V br, V bi) {
            const V er = add(ar, br), ei = sub(ai, bi);
            const V odr = add(ai, bi), odi = sub(br, ar);
            const V vr = cmul_re(odr, odi, t.wr[k], -t.wi[k]);
            const V vi = cmul_im(odr, odi, t.wr[k], t.wi[k]);
            store_bin(k, add(er, vr), add(ei, vi));
            store_bin(kHalf - k, sub(er, vr), sub(vi, ei));
        };
        SPECTRAL_UNROLL for (int j = 1; j <= 3; j++) {
            V zjr, zji, zj8r, zj8i, zmr, zmi, zm8r, zm8i;
            pair_stage4(j, zjr, zji, zj8r, zj8i);
            pair_stage4(8 - j, zmr, zmi, zm8r, zm8i);
            post_pair(j, zjr, zji, zm8r, zm8i);
            post_pair(8 - j, zmr, zmi, zj8r, zj8i);
        }
    }
}

/**
 * A block's 32 frames to its bins' values, local[b * 2 c] and, of a complex bin's imaginary part, c after them: src[n]
 * a frame or null for zeros, with `pre` its snake. The last 6 frames stay in `buf[26..32)` and are moved to the front
 * of the next block where `carried`.
 */
void forward_rows(const float * const * src, const Snake * pre, bool carried, int64_t c, float * buf, float * local,
                  const spectral::Twiddles & t) {
    using namespace spectral;
    constexpr int kShared = 2 * kReach;
    if (carried) std::memcpy(buf, buf + kStep * c, (size_t) (kShared * c) * sizeof(float));
    const int first = carried ? kShared : 0;
    for (int n = first; n < kSize; n++) {
        float * dst = buf + n * c;
        if (src[n]) {
            if (pre) snake_row(src[n], dst, c, *pre);
            else std::memcpy(dst, src[n], (size_t) c * sizeof(float));
        } else {
            // snake(0) = 0 + sin^2(0) * inv_alpha = 0 for all finite parameters.
            std::memset(dst, 0, (size_t) c * sizeof(float));
        }
    }
    forward_from_buf(buf, c, local, t);
}

SPECTRAL_INLINE void inverse_halves(const float * const * yr, const float * const * yi, int64_t g, const spectral::Twiddles & t,
                                    V (&h0r)[8], V (&h0i)[8], V (&h1r)[8], V (&h1i)[8]) {
    using namespace spectral;
    auto pre_pair = [&](int k, V & zr_k, V & zi_k, V & zr_m, V & zi_m) {
        const V ar = vld1q_f32(yr[k] + g), ai = vld1q_f32(yi[k] + g);
        const V br = vld1q_f32(yr[kHalf - k] + g), bi = vld1q_f32(yi[kHalf - k] + g);
        const V er = add(ar, br), ei = sub(ai, bi);
        const V dr = sub(ar, br), di = add(ai, bi);
        const V odr = cmul_re(dr, di, t.wr[k], t.wi[k]);
        const V odi = cmul_im(dr, di, t.wr[k], -t.wi[k]);
        zr_m = add(er, odi);
        zi_m = sub(odr, ei);
        zr_k = sub(er, odi);
        zi_k = add(ei, odr);
    };
    {
        const V y0 = vld1q_f32(yr[0] + g), y16 = vld1q_f32(yr[kHalf] + g);
        h0r[0] = add(y0, y16);
        h0i[0] = sub(y0, y16);
        const V a8 = vld1q_f32(yr[8] + g), ai8 = vld1q_f32(yi[8] + g);
        const V er = add(a8, a8), ei = sub(ai8, ai8);
        const V dr = sub(a8, a8), di = add(ai8, ai8);
        h0r[1] = sub(er, dr);
        h0i[1] = sub(ei, di);
        pre_pair(4, h0r[2], h0i[2], h0r[3], h0i[3]);
        pre_pair(2, h0r[4], h0i[4], h0r[7], h0i[7]);
        pre_pair(6, h0r[6], h0i[6], h0r[5], h0i[5]);
    }
    dft8<true>(h0r, h0i, t);
    {
        pre_pair(1, h1r[0], h1i[0], h1r[7], h1i[7]);
        pre_pair(7, h1r[6], h1i[6], h1r[1], h1i[1]);
        pre_pair(5, h1r[2], h1i[2], h1r[5], h1i[5]);
        pre_pair(3, h1r[4], h1i[4], h1r[3], h1i[3]);
    }
    dft8<true>(h1r, h1i, t);
}

/** A block's bins to its first `outputs` frames, the bias added, into h[m * c]. */
[[gnu::noinline]] void inverse_rows_plain(const float * const * yr, const float * const * yi, const float * bias, int64_t c,
                                          int64_t outputs, float * h, const spectral::Twiddles & t) {
    using namespace spectral;
    for (int64_t g = 0; g < c; g += 4) {
        V h0r[8], h0i[8], h1r[8], h1i[8];
        inverse_halves(yr, yi, g, t, h0r, h0i, h1r, h1i);
        const V bv = vld1q_f32(bias + g);
        if (outputs == kStep) {
            SPECTRAL_UNROLL for (int j = 0; j < 5; j++) {
                V vr, vi;
                if (j == 0) {
                    vr = h1r[0];
                    vi = h1i[0];
                } else if (j == 4) {
                    vr = vnegq_f32(h1i[4]);
                    vi = h1r[4];
                } else {
                    vr = cmul_re(h1r[j], h1i[j], t.qr[j], t.qi[j]);
                    vi = cmul_im(h1r[j], h1i[j], t.qr[j], -t.qi[j]);
                }
                vst1q_f32(h + (2 * j) * c + g, add(add(h0r[j], vr), bv));
                vst1q_f32(h + (2 * j + 1) * c + g, add(add(h0i[j], vi), bv));
                vst1q_f32(h + (2 * j + 16) * c + g, add(sub(h0r[j], vr), bv));
                vst1q_f32(h + (2 * j + 17) * c + g, add(sub(h0i[j], vi), bv));
            }
            SPECTRAL_UNROLL for (int j = 5; j < 8; j++) {
                const V vr = cmul_re(h1r[j], h1i[j], t.qr[j], t.qi[j]);
                const V vi = cmul_im(h1r[j], h1i[j], t.qr[j], -t.qi[j]);
                vst1q_f32(h + (2 * j) * c + g, add(add(h0r[j], vr), bv));
                vst1q_f32(h + (2 * j + 1) * c + g, add(add(h0i[j], vi), bv));
            }
        } else {
            auto emit = [&](int m, V v) {
                if (m < outputs) vst1q_f32(h + m * c + g, add(v, bv));
            };
            SPECTRAL_NO_UNROLL for (int j = 0; j < 8; j++) {
                V vr, vi;
                if (j == 0) {
                    vr = h1r[0];
                    vi = h1i[0];
                } else if (j == 4) {
                    vr = vnegq_f32(h1i[4]);
                    vi = h1r[4];
                } else {
                    vr = cmul_re(h1r[j], h1i[j], t.qr[j], t.qi[j]);
                    vi = cmul_im(h1r[j], h1i[j], t.qr[j], -t.qi[j]);
                }
                emit(2 * j, add(h0r[j], vr));
                emit(2 * j + 1, add(h0i[j], vi));
                if (j < 5) {
                    emit(2 * j + 16, sub(h0r[j], vr));
                    emit(2 * j + 17, sub(h0i[j], vi));
                }
            }
        }
    }
}

/** Full 26-frame inverse fused with snake2 and per-row max-abs into an L1-resident block buffer. */
[[gnu::noinline]] void inverse_rows_snake_full(const float * const * yr, const float * const * yi, const float * bias,
                                               const Snake & s2, int64_t c, float * blk_h, float * max_abs_out,
                                               const spectral::Twiddles & t) {
    using namespace spectral;
    V maxv[kStep];
    for (int m = 0; m < kStep; m++) maxv[m] = set(0);
    const float * alpha_ptr = s2.alpha, * inv_alpha_ptr = s2.inv_alpha;

    for (int64_t g = 0; g < c; g += 4) {
        V h0r[8], h0i[8], h1r[8], h1i[8];
        inverse_halves(yr, yi, g, t, h0r, h0i, h1r, h1i);
        const V bv = vld1q_f32(bias + g);
        const V alpha = vld1q_f32(alpha_ptr + g);
        const V inv_alpha = vld1q_f32(inv_alpha_ptr + g);

        auto emit4 = [&](int m0, V v0, int m1, V v1, int m2, V v2, int m3, V v3) {
            const V r0 = snake_vec(add(v0, bv), alpha, inv_alpha);
            const V r1 = snake_vec(add(v1, bv), alpha, inv_alpha);
            const V r2 = snake_vec(add(v2, bv), alpha, inv_alpha);
            const V r3 = snake_vec(add(v3, bv), alpha, inv_alpha);
            vst1q_f32(blk_h + m0 * c + g, r0);
            vst1q_f32(blk_h + m1 * c + g, r1);
            vst1q_f32(blk_h + m2 * c + g, r2);
            vst1q_f32(blk_h + m3 * c + g, r3);
            maxv[m0] = vmaxq_f32(maxv[m0], vabsq_f32(r0));
            maxv[m1] = vmaxq_f32(maxv[m1], vabsq_f32(r1));
            maxv[m2] = vmaxq_f32(maxv[m2], vabsq_f32(r2));
            maxv[m3] = vmaxq_f32(maxv[m3], vabsq_f32(r3));
        };
        // Keep j=0..4 rolled so sin2_ps stays a single compact 4x-unrolled body instead of 20+ inlined copies.
        SPECTRAL_NO_UNROLL for (int j = 0; j < 5; j++) {
            V vr, vi;
            if (j == 0) {
                vr = h1r[0];
                vi = h1i[0];
            } else if (j == 4) {
                vr = vnegq_f32(h1i[4]);
                vi = h1r[4];
            } else {
                vr = cmul_re(h1r[j], h1i[j], t.qr[j], t.qi[j]);
                vi = cmul_im(h1r[j], h1i[j], t.qr[j], -t.qi[j]);
            }
            emit4(2 * j, add(h0r[j], vr), 2 * j + 1, add(h0i[j], vi),
                  2 * j + 16, sub(h0r[j], vr), 2 * j + 17, sub(h0i[j], vi));
        }
        {
            const V v10 = add(h0r[5], cmul_re(h1r[5], h1i[5], t.qr[5], t.qi[5]));
            const V v11 = add(h0i[5], cmul_im(h1r[5], h1i[5], t.qr[5], -t.qi[5]));
            const V v12 = add(h0r[6], cmul_re(h1r[6], h1i[6], t.qr[6], t.qi[6]));
            const V v13 = add(h0i[6], cmul_im(h1r[6], h1i[6], t.qr[6], -t.qi[6]));
            emit4(10, v10, 11, v11, 12, v12, 13, v13);
        }
        {
            const V r0 = snake_vec(add(add(h0r[7], cmul_re(h1r[7], h1i[7], t.qr[7], t.qi[7])), bv), alpha, inv_alpha);
            const V r1 = snake_vec(add(add(h0i[7], cmul_im(h1r[7], h1i[7], t.qr[7], -t.qi[7])), bv), alpha, inv_alpha);
            vst1q_f32(blk_h + 14 * c + g, r0);
            vst1q_f32(blk_h + 15 * c + g, r1);
            maxv[14] = vmaxq_f32(maxv[14], vabsq_f32(r0));
            maxv[15] = vmaxq_f32(maxv[15], vabsq_f32(r1));
        }
    }
    for (int m = 0; m < kStep; m++) max_abs_out[m] = vmaxvq_f32(maxv[m]);
}

[[gnu::noinline]] void inverse_rows_snake_tail(const float * const * yr, const float * const * yi, const float * bias,
                                               const Snake & s2, int64_t c, int64_t outputs, float * blk_h,
                                               float * max_abs_out, const spectral::Twiddles & t) {
    using namespace spectral;
    V maxv[kStep];
    for (int m = 0; m < outputs; m++) maxv[m] = set(0);
    const float * alpha_ptr = s2.alpha, * inv_alpha_ptr = s2.inv_alpha;

    for (int64_t g = 0; g < c; g += 4) {
        V h0r[8], h0i[8], h1r[8], h1i[8];
        inverse_halves(yr, yi, g, t, h0r, h0i, h1r, h1i);
        const V bv = vld1q_f32(bias + g);
        const V alpha = vld1q_f32(alpha_ptr + g), inv_alpha = vld1q_f32(inv_alpha_ptr + g);
        auto emit = [&](int m, V v) {
            if (m < outputs) {
                const V r = snake_vec(add(v, bv), alpha, inv_alpha);
                vst1q_f32(blk_h + m * c + g, r);
                maxv[m] = vmaxq_f32(maxv[m], vabsq_f32(r));
            }
        };
        SPECTRAL_NO_UNROLL for (int j = 0; j < 8; j++) {
            V vr, vi;
            if (j == 0) {
                vr = h1r[0];
                vi = h1i[0];
            } else if (j == 4) {
                vr = vnegq_f32(h1i[4]);
                vi = h1r[4];
            } else {
                vr = cmul_re(h1r[j], h1i[j], t.qr[j], t.qi[j]);
                vi = cmul_im(h1r[j], h1i[j], t.qr[j], -t.qi[j]);
            }
            emit(2 * j, add(h0r[j], vr));
            emit(2 * j + 1, add(h0i[j], vi));
            if (j < 5) {
                emit(2 * j + 16, sub(h0r[j], vr));
                emit(2 * j + 17, sub(h0i[j], vi));
            }
        }
    }
    for (int m = 0; m < outputs; m++) max_abs_out[m] = vmaxvq_f32(maxv[m]);
}

/**
 * Forward DFT + per-bin products of a group's n pieces into y[at_y[b]], filling at_y[] for the caller's inverse pass.
 */
template <class Row>
float * spectral_forward_and_gemm(const Isa & isa, const Packed * bins, int64_t c, const Piece * pieces, int64_t n,
                                  const Row & row, const Snake * pre, const spectral::Twiddles & t, int64_t (&at_y)[spectral::kBins]) {
    using namespace spectral;
    int64_t nb = 0;
    for (int64_t i = 0; i < n; i++) nb += (pieces[i].s1 - pieces[i].s0 + kStep - 1) / kStep;
    const Form f = form(isa, bins[0].format);
    int64_t rows[kBins], at_bytes[kBins], at_rows[kBins], total_bytes = 0, total_rows = 0;
    for (int b = 0; b < kBins; b++) {
        rows[b] = is_real(b) ? nb : 2 * nb;
        at_bytes[b] = total_bytes;
        at_rows[b] = total_rows;
        at_y[b] = total_rows * c + b * kSkew;
        total_bytes += rows[b] * row_bytes(f, bins[b].in);
        total_rows += rows[b];
    }
    float * local = t_spec_local.get(kBins * 2 * c);
    float * buf = t_spec_buf.get(kSize * c);
    uint8_t * x = t_spec_rows.get(total_bytes);
    float * scales = t_spec_scales.get(total_rows);
    float * y = t_spec_y.get(total_rows * c + kBins * kSkew);
    for (int64_t i = 0, j = 0; i < n; i++) {
        for (int64_t s = pieces[i].s0; s < pieces[i].s1; s += kStep, j++) {
            const float * src[kSize];
            for (int k = 0; k < kSize; k++) src[k] = row(i, s - kReach + k);
            forward_rows(src, pre, s > pieces[i].s0, c, buf, local, t);
            for (int b = 0; b < kBins; b++) {
                const int64_t bytes = row_bytes(f, bins[b].in), at = is_real(b) ? j : 2 * j;
                store_rows(f, local + b * 2 * c, !is_real(b), c, x + at_bytes[b] + at * bytes, bytes, scales + at_rows[b] + at);
            }
        }
    }
    if ((int64_t) t_spec_zeros.size() < c) t_spec_zeros.assign((size_t) c, 0.0f);
    for (int b = 0; b < kBins; b++) {
        const Product q{y + at_y[b], c, rows[b], &bins[b], t_spec_zeros.data(), f == Form::Int8 ? scales + at_rows[b] : nullptr,
                        {{x + at_bytes[b], 0, 0, rows[b], 0}}, 1};
        run_rows(isa, q, 0, rows[b], 0, panels(bins[b].out, layout(isa, bins[b].format)));
    }
    return y;
}

int64_t spectral_channels(const Packed * bins) {
    const int64_t c = bins[0].in;
    if (bins[0].format == Format::F16 || bins[0].format == Format::Q8_0 || c % 16 != 0 || bins[1].in != 2 * c || bins[1].out != c) {
        throw std::logic_error("a spectral convolution is packed F32, BF16 or int8 for channels a multiple of 16");
    }
    return c;
}

}  // namespace

void spectral_unit(const Isa & isa, float * x, int64_t t, const ResidualUnit & u) {
    using namespace spectral;
    const Packed & w2 = *u.conv2;
    const int64_t c = spectral_channels(u.spectrum), d = u.dilation;
    if (w2.k != 1 || w2.in != c || w2.out != c) throw std::logic_error("a spectral residual unit's conv2 is not a linear layer back to its input");
    const Twiddles & tw = twiddles();
    const Blocks blocks{t, d};
    const Groups groups(blocks, d, group_blocks(layout(isa, u.spectrum[0].format), total_blocks(blocks, d)));
    // A group writes its sums over its input, so the pieces beside its own read the frames beyond them from copies.
    std::vector<float> halo(groups.pieces.size() * 2 * kReach * (size_t) c);
    for (size_t i = 0; i < groups.pieces.size(); i++) {
        const Piece & g = groups.pieces[i];
        for (int64_t k = 0; k < 2 * kReach; k++) {
            const int64_t s = k < kReach ? g.s0 - kReach + k : g.s1 + k - kReach;
            if (s >= 0 && s < blocks.frames(g.phase)) std::memcpy(&halo[(i * 2 * kReach + (size_t) k) * (size_t) c], x + (s * d + g.phase) * c, (size_t) c * 4);
        }
    }
    parallel_for(groups.size(), [&](int64_t group) {
        const size_t first = groups.first[(size_t) group];
        const Piece * pieces = &groups.pieces[first];
        const int64_t n_pieces = (int64_t) (groups.first[(size_t) group + 1] - first);
        int64_t n = 0;
        for (int64_t i = 0; i < n_pieces; i++) n += pieces[i].s1 - pieces[i].s0;
        auto row = [&](int64_t i, int64_t s) -> const float * {
            const Piece & g = pieces[i];
            const float * near = &halo[(first + (size_t) i) * 2 * kReach * (size_t) c];
            if (s < 0 || s >= blocks.frames(g.phase)) return nullptr;
            if (s < g.s0) return near + (s - g.s0 + kReach) * c;
            if (s >= g.s1) return near + (kReach + s - g.s1) * c;
            return x + (s * d + g.phase) * c;
        };
        int64_t at_y[kBins];
        const float * y = spectral_forward_and_gemm(isa, u.spectrum, c, pieces, n_pieces, row, &u.snake1, tw, at_y);

        // Inverse DFT + snake2 + input rounding per 26-frame block so the intermediate frames stay inside L1.
        const Form f2 = form(isa, w2.format);
        const int64_t bytes = row_bytes(f2, c);
        uint8_t * in = t_spec_rows2.get(n * bytes);
        float * scales = f2 == Form::Int8 ? t_spec_scales.get(n) : nullptr;
        float * blk_h = t_spec_h.get(kStep * c);
        float * tmp = f2 == Form::Int8 ? nullptr : t_spec_tmp.get(c);
        int64_t r_out = 0;
        for (int64_t i = 0, j = 0; i < n_pieces; i++) {
            for (int64_t s = pieces[i].s0; s < pieces[i].s1; s += kStep, j++) {
                const float * yr[kBins], * yi[kBins];
                for (int b = 0; b < kBins; b++) {
                    yr[b] = y + at_y[b] + (is_real(b) ? j : 2 * j) * c;
                    yi[b] = yr[b] + c;
                }
                const int64_t outputs = std::min<int64_t>(kStep, pieces[i].s1 - s);
                if (f2 == Form::Int8) {
                    float max_abs[kStep];
                    if (outputs == kStep) inverse_rows_snake_full(yr, yi, u.bias1, u.snake2, c, blk_h, max_abs, tw);
                    else inverse_rows_snake_tail(yr, yi, u.bias1, u.snake2, c, outputs, blk_h, max_abs, tw);
                    for (int64_t m = 0; m < outputs; m++) {
                        scales[r_out + m] = quantize_row(blk_h + m * c, c, max_abs[m],
                                                         reinterpret_cast<int8_t *>(in + (r_out + m) * bytes));
                    }
                } else {
                    inverse_rows_plain(yr, yi, u.bias1, c, outputs, blk_h, tw);
                    for (int64_t m = 0; m < outputs; m++) {
                        snake_round_row(f2, c, blk_h + m * c, u.snake2, tmp, in + (r_out + m) * bytes, nullptr);
                    }
                }
                r_out += outputs;
            }
        }

        // Run conv2 and add back into x in kChunk-row slices so conv2's output stays warm in cache.
        float * a_buf = t_spec_a.get(kChunk * c);
        const int64_t ot2 = panels(c, layout(isa, w2.format));
        int64_t pi = 0, ps = pieces[0].s0;
        for (int64_t r0 = 0; r0 < n; r0 += kChunk) {
            const int64_t nr = std::min<int64_t>(kChunk, n - r0);
            const Product q{a_buf, c, n, &w2, u.bias2, scales, {{in, 0, 0, n, 0}}, 1, r0};
            run_rows(isa, q, r0, r0 + nr, 0, ot2);
            const float * a = a_buf;
            int64_t left = nr;
            while (left > 0) {
                const int64_t take = std::min<int64_t>(left, pieces[pi].s1 - ps);
                const int64_t phase = pieces[pi].phase;
                for (int64_t m = 0; m < take; m++, ps++, a += c) {
                    float * xr = x + (ps * d + phase) * c;
                    for (int64_t k = 0; k < c; k += 16) {
                        const float32x4_t v0 = vaddq_f32(vld1q_f32(xr + k), vld1q_f32(a + k));
                        const float32x4_t v1 = vaddq_f32(vld1q_f32(xr + k + 4), vld1q_f32(a + k + 4));
                        const float32x4_t v2 = vaddq_f32(vld1q_f32(xr + k + 8), vld1q_f32(a + k + 8));
                        const float32x4_t v3 = vaddq_f32(vld1q_f32(xr + k + 12), vld1q_f32(a + k + 12));
                        vst1q_f32(xr + k, v0);
                        vst1q_f32(xr + k + 4, v1);
                        vst1q_f32(xr + k + 8, v2);
                        vst1q_f32(xr + k + 12, v3);
                    }
                }
                left -= take;
                if (ps == pieces[pi].s1 && ++pi < n_pieces) ps = pieces[pi].s0;
            }
        }
    });
}

void conv1d_spectral(const Isa & isa, const float * x, int64_t t, const Packed * bins, const float * bias, int64_t dilation, float * y) {
    using namespace spectral;
    const int64_t c = spectral_channels(bins), d = dilation;
    const Twiddles & tw = twiddles();
    const Blocks blocks{t, d};
    const Groups groups(blocks, d, group_blocks(layout(isa, bins[0].format), total_blocks(blocks, d)));
    parallel_for(groups.size(), [&](int64_t group) {
        const size_t first = groups.first[(size_t) group];
        const Piece * pieces = &groups.pieces[first];
        const int64_t n_pieces = (int64_t) (groups.first[(size_t) group + 1] - first);
        auto row = [&](int64_t i, int64_t s) -> const float * {
            return s >= 0 && s < blocks.frames(pieces[i].phase) ? x + (s * d + pieces[i].phase) * c : nullptr;
        };
        int64_t at_y[kBins];
        const float * spec_y = spectral_forward_and_gemm(isa, bins, c, pieces, n_pieces, row, nullptr, tw, at_y);
        float * blk_h = t_spec_h.get(kStep * c);
        for (int64_t i = 0, j = 0; i < n_pieces; i++) {
            for (int64_t s = pieces[i].s0; s < pieces[i].s1; s += kStep, j++) {
                const float * yr[kBins], * yi[kBins];
                for (int b = 0; b < kBins; b++) {
                    yr[b] = spec_y + at_y[b] + (is_real(b) ? j : 2 * j) * c;
                    yi[b] = yr[b] + c;
                }
                const int64_t outputs = std::min<int64_t>(kStep, pieces[i].s1 - s);
                inverse_rows_plain(yr, yi, bias, c, outputs, blk_h, tw);
                for (int64_t m = 0; m < outputs; m++) {
                    std::memcpy(y + ((s + m) * d + pieces[i].phase) * c, blk_h + m * c, (size_t) c * sizeof(float));
                }
            }
        }
    });
}

void release_spectral_scratch() {
    t_spec_local = {};
    t_spec_scales = {};
    t_spec_y = {};
    t_spec_h = {};
    t_spec_a = {};
    t_spec_tmp = {};
    t_spec_buf = {};
    t_spec_rows = {};
    t_spec_rows2 = {};
    std::vector<float>().swap(t_spec_zeros);
}

}  // namespace irodori::neon
