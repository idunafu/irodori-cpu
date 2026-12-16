// The ARM sets' side of the codec's residual convolutions through 32-point DFTs (spectral.h): the convolution alone,
// and the residual unit built on it.

#include <cstring>
#include <stdexcept>

#include "neon-products.h"
#include "spectral.h"

namespace irodori::neon {

namespace {

// spectral::Fft's operations on 4 channels at once. The file is built without contraction (CMakeLists.txt): GCC would
// otherwise fuse a mul and an add that the plain kernels round apart.
struct Lanes {
    using V = float32x4_t;
    static V add(V a, V b) { return vaddq_f32(a, b); }
    static V sub(V a, V b) { return vsubq_f32(a, b); }
    static V mul(V a, V b) { return vmulq_f32(a, b); }
    static V fmadd(V a, V b, V c) { return vfmaq_f32(c, a, b); }
    static V fmsub(V a, V b, V c) { return vfmaq_f32(vnegq_f32(c), a, b); }
    static V neg(V a) { return vnegq_f32(a); }
    static V set(float v) { return vdupq_n_f32(v); }
};
using Fft = spectral::Fft<Lanes>;

// Blocks go through their products in groups, so that each bin's weights are read once for them, and a group takes
// blocks of several phases, so that its tiles are full: 16 blocks are 32 rows of a complex bin, a tile of the sme set, and
// 18 are 36, tiles of 6 rows. When total blocks are fewer than one full group per thread, shrink the group (keeping
// complex bins a multiple of the tile's rows) so every thread gets work.
inline int64_t group_blocks(const Layout & l, int64_t total) {
    const int64_t max_size = l.rows == 6 ? 18 : 16;
    const int64_t want = std::max<int64_t>(1, threads());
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

thread_local Scratch<float> t_spec_local, t_spec_scales, t_spec_y, t_spec_h, t_spec_a, t_spec_tmp, t_spec_carry;
thread_local Scratch<uint8_t> t_spec_rows, t_spec_rows2;

/**
 * A bin's input rows of a block in their form from its values v: a real bin's one row of c; a complex bin's [Ur, Ui]
 * rounded once, then the rows [Ur, -Ui] and [Ui, Ur], `bytes` apart. Negating a rounded value flips its sign, which
 * rounding the negated value gives too, int8's |q| being at most 127.
 */
void store_rows(Form f, const float * v, bool complex, int64_t c, uint8_t * r0, int64_t bytes, float * scale) {
    round_row(f, complex ? 2 * c : c, v, r0, scale);
    if (!complex) return;
    uint8_t * r1 = r0 + bytes;
    if (f == Form::Int8) {
        scale[1] = scale[0];
        int8_t * q0 = reinterpret_cast<int8_t *>(r0), * q1 = reinterpret_cast<int8_t *>(r1);
        for (int64_t i = 0; i < c; i += 16) {
            const int8x16_t re = vld1q_s8(q0 + i), im = vld1q_s8(q0 + c + i);
            vst1q_s8(q1 + i, im);
            vst1q_s8(q1 + c + i, re);
            vst1q_s8(q0 + c + i, vnegq_s8(im));
        }
        std::memset(q1 + 2 * c, 0, (size_t) (bytes - 2 * c));
        return;
    }
    if (f == Form::BF16) {
        uint16_t * b0 = reinterpret_cast<uint16_t *>(r0), * b1 = reinterpret_cast<uint16_t *>(r1);
        for (int64_t i = 0; i < c; i += 8) {
            const uint16x8_t re = vld1q_u16(b0 + i), im = vld1q_u16(b0 + c + i);
            vst1q_u16(b1 + i, im);
            vst1q_u16(b1 + c + i, re);
            vst1q_u16(b0 + c + i, veorq_u16(im, vdupq_n_u16(0x8000)));
        }
        return;
    }
    float * f0 = reinterpret_cast<float *>(r0), * f1 = reinterpret_cast<float *>(r1);
    for (int64_t i = 0; i < c; i += 4) {
        const float32x4_t re = vld1q_f32(f0 + i), im = vld1q_f32(f0 + c + i);
        vst1q_f32(f1 + i, im);
        vst1q_f32(f1 + c + i, re);
        vst1q_f32(f0 + c + i, vnegq_f32(im));
    }
}

/**
 * A block's 32 frames to its bins' values, local[b * 2 c] and, of a complex bin's imaginary part, c after them: src[n]
 * a frame or null for zeros, with `pre` its snake. The last 6 frames are the next block's first: they are left in
 * `carry`, and taken from there where `carried`.
 */
void forward_rows(const float * const * src, const Snake * pre, bool carried, int64_t c, float * carry, float * local) {
    using namespace spectral;
    constexpr int kShared = 2 * kReach;
    const int first = carried ? kShared : 0;
    for (int64_t g = 0; g < c; g += 4) {
        float32x4_t u[kSize], ur[kBins], ui[kBins];
        UNROLL for (int n = 0; n < kShared; n++) u[n] = vld1q_f32(carry + n * c + g);
        for (int n = first; n < kSize; n++) {
            const float32x4_t v = src[n] ? vld1q_f32(src[n] + g) : set(0);
            u[n] = pre ? snake_ps(v, *pre, g, 4) : v;
        }
        UNROLL for (int n = 0; n < kShared; n++) vst1q_f32(carry + n * c + g, u[kStep + n]);
        Fft::forward(u, ur, ui);
        SPECTRAL_UNROLL for (int b = 0; b < kBins; b++) {
            vst1q_f32(local + b * 2 * c + g, ur[b]);
            if (!is_real(b)) vst1q_f32(local + b * 2 * c + c + g, ui[b]);
        }
    }
}

/** A block's bins to its first `outputs` frames, the bias added, into h[m * c]. */
void inverse_rows(const float * const * yr, const float * const * yi, const float * bias, int64_t c, int64_t outputs, float * h) {
    using namespace spectral;
    for (int64_t g = 0; g < c; g += 4) {
        float32x4_t re[kBins], im[kBins], v[kSize];
        SPECTRAL_UNROLL for (int b = 0; b < kBins; b++) {
            re[b] = vld1q_f32(yr[b] + g);
            im[b] = is_real(b) ? set(0) : vld1q_f32(yi[b] + g);
        }
        Fft::inverse(re, im, v);
        const float32x4_t bv = vld1q_f32(bias + g);
        if (outputs == kStep) {
            SPECTRAL_UNROLL for (int m = 0; m < kStep; m++) vst1q_f32(h + m * c + g, vaddq_f32(v[m], bv));
        } else {
            for (int64_t m = 0; m < outputs; m++) vst1q_f32(h + m * c + g, vaddq_f32(v[m], bv));
        }
    }
}

/**
 * The outputs of a group's n pieces, the bias added, one after the other into h, c values each. row(i, s) is input frame
 * s of piece i's phase, or null for zeros; with `pre`, its snake is taken as it is read, as snake_row() takes it.
 */
template <class Row>
void spectral_rows(const Isa & isa, const Packed * bins, int64_t c, const Piece * pieces, int64_t n, const Row & row, const Snake * pre,
                   const float * bias, float * h) {
    using namespace spectral;
    int64_t nb = 0;
    for (int64_t i = 0; i < n; i++) nb += (pieces[i].s1 - pieces[i].s0 + kStep - 1) / kStep;
    const Form f = form(isa, bins[0].format);
    int64_t rows[kBins], at_bytes[kBins], at_rows[kBins], at_y[kBins], total_bytes = 0, total_rows = 0;
    for (int b = 0; b < kBins; b++) {
        rows[b] = is_real(b) ? nb : 2 * nb;
        at_bytes[b] = total_bytes;
        at_rows[b] = total_rows;
        at_y[b] = total_rows * c + b * kSkew;
        total_bytes += rows[b] * row_bytes(f, bins[b].in);
        total_rows += rows[b];
    }
    float * local = t_spec_local.get(kBins * 2 * c);
    float * carry = t_spec_carry.get(2 * kReach * c);
    uint8_t * x = t_spec_rows.get(total_bytes);
    float * scales = t_spec_scales.get(total_rows);
    float * y = t_spec_y.get(total_rows * c + kBins * kSkew);
    for (int64_t i = 0, j = 0; i < n; i++) {
        for (int64_t s = pieces[i].s0; s < pieces[i].s1; s += kStep, j++) {
            const float * src[kSize];
            for (int k = 0; k < kSize; k++) src[k] = row(i, s - kReach + k);
            forward_rows(src, pre, s > pieces[i].s0, c, carry, local);
            for (int b = 0; b < kBins; b++) {
                const int64_t bytes = row_bytes(f, bins[b].in), at = is_real(b) ? j : 2 * j;
                store_rows(f, local + b * 2 * c, !is_real(b), c, x + at_bytes[b] + at * bytes, bytes, scales + at_rows[b] + at);
            }
        }
    }
    const std::vector<float> zero_bias((size_t) c, 0.0f);
    for (int b = 0; b < kBins; b++) {
        const Product q{y + at_y[b], c, rows[b], &bins[b], zero_bias.data(), f == Form::Int8 ? scales + at_rows[b] : nullptr,
                        {{x + at_bytes[b], 0, 0, rows[b], 0}}, 1};
        run_rows(isa, q, 0, rows[b], 0, panels(bins[b].out, layout(isa, bins[b].format)));
    }
    for (int64_t i = 0, j = 0; i < n; i++) {
        for (int64_t s = pieces[i].s0; s < pieces[i].s1; s += kStep, j++) {
            const float * yr[kBins], * yi[kBins];
            for (int b = 0; b < kBins; b++) {
                yr[b] = y + at_y[b] + (is_real(b) ? j : 2 * j) * c;
                yi[b] = yr[b] + c;
            }
            const int64_t outputs = std::min<int64_t>(kStep, pieces[i].s1 - s);
            inverse_rows(yr, yi, bias, c, outputs, h);
            h += outputs * c;
        }
    }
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
        float * h = t_spec_h.get(n * c);
        spectral_rows(isa, u.spectrum, c, pieces, n_pieces, row, &u.snake1, u.bias1, h);
        const Form f2 = form(isa, w2.format);
        const int64_t bytes = row_bytes(f2, c);
        uint8_t * in = t_spec_rows2.get(n * bytes);
        float * scales = t_spec_scales.get(n);
        float * tmp = t_spec_tmp.get(c);
        for (int64_t r = 0; r < n; r++) snake_round_row(f2, c, h + r * c, u.snake2, tmp, in + r * bytes, scales + r);
        float * a = t_spec_a.get(n * c);
        const Product q{a, c, n, &w2, u.bias2, f2 == Form::Int8 ? scales : nullptr, {{in, 0, 0, n, 0}}, 1};
        run_rows(isa, q, 0, n, 0, panels(c, layout(isa, w2.format)));
        for (int64_t i = 0; i < n_pieces; i++) {
            for (int64_t s = pieces[i].s0; s < pieces[i].s1; s++, a += c) {
                float * xr = x + (s * d + pieces[i].phase) * c;
                for (int64_t k = 0; k < c; k += 4) vst1q_f32(xr + k, vaddq_f32(vld1q_f32(xr + k), vld1q_f32(a + k)));
            }
        }
    });
}

void conv1d_spectral(const Isa & isa, const float * x, int64_t t, const Packed * bins, const float * bias, int64_t dilation, float * y) {
    using namespace spectral;
    const int64_t c = spectral_channels(bins), d = dilation;
    const Blocks blocks{t, d};
    const Groups groups(blocks, d, group_blocks(layout(isa, bins[0].format), total_blocks(blocks, d)));
    parallel_for(groups.size(), [&](int64_t group) {
        const size_t first = groups.first[(size_t) group];
        const Piece * pieces = &groups.pieces[first];
        const int64_t n_pieces = (int64_t) (groups.first[(size_t) group + 1] - first);
        int64_t n = 0;
        for (int64_t i = 0; i < n_pieces; i++) n += pieces[i].s1 - pieces[i].s0;
        auto row = [&](int64_t i, int64_t s) -> const float * {
            return s >= 0 && s < blocks.frames(pieces[i].phase) ? x + (s * d + pieces[i].phase) * c : nullptr;
        };
        const float * h = t_spec_h.get(n * c);
        spectral_rows(isa, bins, c, pieces, n_pieces, row, nullptr, bias, t_spec_h.get(n * c));
        for (int64_t i = 0; i < n_pieces; i++) {
            for (int64_t s = pieces[i].s0; s < pieces[i].s1; s++, h += c) std::memcpy(y + (s * d + pieces[i].phase) * c, h, (size_t) c * 4);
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
    t_spec_carry = {};
    t_spec_rows = {};
    t_spec_rows2 = {};
}

}  // namespace irodori::neon
