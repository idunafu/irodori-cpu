// The AVX2 side of the codec's residual convolutions through 32-point DFTs (kernels/spectral.h):
// the convolution alone, and the residual unit built on it.

#include <immintrin.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "kernels/spectral.h"
#include "numeric.h"
#include "products.h"

namespace irodori::avx2 {

namespace {

// spectral::Fft's operations on 8 channels at once, matching plain lane by lane to the bit.
struct Lanes {
    using V = __m256;
    static V add(V a, V b) { return _mm256_add_ps(a, b); }
    static V sub(V a, V b) { return _mm256_sub_ps(a, b); }
    static V mul(V a, V b) { return _mm256_mul_ps(a, b); }
    static V fmadd(V a, V b, V c) { return _mm256_fmadd_ps(a, b, c); }
    static V fmsub(V a, V b, V c) { return _mm256_fmsub_ps(a, b, c); }
    static V neg(V a) { return _mm256_castsi256_ps(_mm256_xor_si256(_mm256_castps_si256(a), _mm256_set1_epi32(INT32_MIN))); }
    static V set(float v) { return _mm256_set1_ps(v); }
};
using Fft = spectral::Fft<Lanes>;

constexpr int64_t kGroupBlocks = 16;

thread_local Scratch<float> t_spec_local, t_spec_scales, t_spec_y, t_spec_h, t_spec_a, t_spec_tmp;
thread_local Scratch<uint8_t> t_spec_u8, t_spec_u8b;

void store_rows(const Packed & w, const float * v, bool complex, int64_t c, uint8_t * r0, int64_t rb, bool vnni,
                float * scale) {
    uint8_t * r1 = r0 + rb;
    if (w.format == Format::F32) {
        float * f0 = reinterpret_cast<float *>(r0), * f1 = reinterpret_cast<float *>(r1);
        std::memcpy(f0, v, (size_t) (complex ? 2 * c : c) * 4);
        if (!complex) return;
        for (int64_t i = 0; i < c; i += 8) {
            const __m256 re = _mm256_loadu_ps(v + i), im = _mm256_loadu_ps(v + c + i);
            _mm256_storeu_ps(f1 + i, im);
            _mm256_storeu_ps(f1 + c + i, re);
            _mm256_storeu_ps(f0 + c + i, Lanes::neg(im));
        }
        return;
    }
    if (w.format == Format::BF16) {
        uint16_t * b0 = reinterpret_cast<uint16_t *>(r0), * b1 = reinterpret_cast<uint16_t *>(r1);
        round_row(w, v, b0, nullptr, vnni, nullptr);
        if (!complex) return;
        const __m128i sign = _mm_set1_epi16((short) 0x8000);
        for (int64_t i = 0; i < c; i += 8) {
            const __m128i re = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b0 + i));
            const __m128i im = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b0 + c + i));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(b1 + i), im);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(b1 + c + i), re);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(b0 + c + i), _mm_xor_si128(im, sign));
        }
        return;
    }
    round_row(w, v, nullptr, r0, vnni, scale);
    if (!complex) return;
    scale[1] = scale[0];
    if (vnni) {
        const __m128i zero16 = _mm_setzero_si128();
        const __m256i zero32 = _mm256_setzero_si256();
        int64_t i = 0;
        for (; i + 32 <= c; i += 32) {
            const __m256i re = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(r0 + i));
            const __m256i im = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(r0 + c + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(r1 + i), im);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(r1 + c + i), re);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(r0 + c + i), _mm256_sub_epi8(zero32, im));
        }
        for (; i + 16 <= c; i += 16) {
            const __m128i re = _mm_loadu_si128(reinterpret_cast<const __m128i *>(r0 + i));
            const __m128i im = _mm_loadu_si128(reinterpret_cast<const __m128i *>(r0 + c + i));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(r1 + i), im);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(r1 + c + i), re);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(r0 + c + i), _mm_sub_epi8(zero16, im));
        }
        return;
    }
    int16_t * s0 = reinterpret_cast<int16_t *>(r0), * s1 = reinterpret_cast<int16_t *>(r1);
    const __m256i zero = _mm256_setzero_si256();
    for (int64_t i = 0; i < c; i += 16) {
        const __m256i re = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(s0 + i));
        const __m256i im = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(s0 + c + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(s1 + i), im);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(s1 + c + i), re);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(s0 + c + i), _mm256_sub_epi16(zero, im));
    }
}

template <class Row>
void spectral_rows(const Products & products, const Packed * bins, int64_t c, int64_t s0, int64_t s1, const Row & row,
                   const Snake * pre, const float * bias, float * h) {
    using namespace spectral;
    const int64_t nb = (s1 - s0 + kStep - 1) / kStep, groups = c / 8;
    int64_t rows[kBins], at_u8[kBins], at_rows[kBins], u8_bytes = 0, total_rows = 0;
    for (int b = 0; b < kBins; b++) {
        rows[b] = is_real(b) ? nb : 2 * nb;
        at_u8[b] = u8_bytes;
        at_rows[b] = total_rows;
        u8_bytes += rows[b] * products.row_bytes(bins[b]);
        total_rows += rows[b];
    }
    float * local = t_spec_local.get(kBins * 2 * c);
    uint8_t * u8 = t_spec_u8.get(u8_bytes);
    float * scales = t_spec_scales.get(total_rows);
    float * y = t_spec_y.get(total_rows * c);
    for (int64_t j = 0; j < nb; j++) {
        const int64_t first = s0 + j * kStep - kReach;
        const float * src[kSize];
        for (int n = 0; n < kSize; n++) src[n] = row(first + n);
        for (int64_t g = 0; g < groups; g++) {
            __m256 u[kSize], ur[kBins], ui[kBins];
            const __m256 alpha = pre ? _mm256_loadu_ps(pre->alpha + g * 8) : _mm256_setzero_ps();
            const __m256 inv_alpha = pre ? _mm256_loadu_ps(pre->inv_alpha + g * 8) : _mm256_setzero_ps();
            for (int n = 0; n < kSize; n++) {
                if (!src[n]) {
                    u[n] = _mm256_setzero_ps();
                    continue;
                }
                const __m256 v = _mm256_loadu_ps(src[n] + g * 8);
                u[n] = pre ? _mm256_fmadd_ps(sin2_ps(_mm256_mul_ps(v, alpha)), inv_alpha, v) : v;
            }
            Fft::forward(u, ur, ui);
            for (int b = 0; b < kBins; b++) {
                _mm256_storeu_ps(local + b * 2 * c + g * 8, ur[b]);
                if (!is_real(b)) _mm256_storeu_ps(local + b * 2 * c + c + g * 8, ui[b]);
            }
        }
        for (int b = 0; b < kBins; b++) {
            const int64_t rb = products.row_bytes(bins[b]);
            const int64_t at = is_real(b) ? j : 2 * j;
            store_rows(bins[b], local + b * 2 * c, !is_real(b), c, u8 + at_u8[b] + at * rb, rb, products.vnni,
                       scales + at_rows[b] + at);
        }
    }
    const std::vector<float> zero_bias((size_t) c, 0.0f);
    const std::vector<uint8_t> zeros((size_t) (8 * c), 0);
    const float zero_scale = 0.0f;
    for (int b = 0; b < kBins; b++) {
        Product q{y + at_rows[b] * c, c, rows[b], &bins[b], zero_bias.data(),
                  bins[b].format == Format::Int8 ? scales + at_rows[b] : nullptr, {{u8 + at_u8[b], 0, 0, rows[b], 0}}, 1};
        products.run_rows(q, 0, rows[b], 0, products.output_tiles(bins[b]), zeros.data(), &zero_scale);
    }
    for (int64_t j = 0; j < nb; j++) {
        const int64_t outputs = std::min<int64_t>(kStep, s1 - s0 - j * kStep);
        for (int64_t g = 0; g < groups; g++) {
            __m256 yr[kBins], yi[kBins], v[kSize];
            for (int b = 0; b < kBins; b++) {
                const float * yb = y + at_rows[b] * c + g * 8;
                if (is_real(b)) {
                    yr[b] = _mm256_loadu_ps(yb + j * c);
                    yi[b] = _mm256_setzero_ps();
                } else {
                    yr[b] = _mm256_loadu_ps(yb + 2 * j * c);
                    yi[b] = _mm256_loadu_ps(yb + (2 * j + 1) * c);
                }
            }
            Fft::inverse(yr, yi, v);
            const __m256 bv = _mm256_loadu_ps(bias + g * 8);
            for (int64_t m = 0; m < outputs; m++) {
                _mm256_storeu_ps(h + (j * kStep + m) * c + g * 8, _mm256_add_ps(v[m], bv));
            }
        }
    }
}

int64_t spectral_channels(const Packed * bins) {
    const int64_t c = bins[0].in;
    if (bins[0].format == Format::F16 || bins[0].format == Format::Q8_0 || c % 16 != 0 || bins[1].in != 2 * c ||
        bins[1].out != c) {
        throw std::logic_error("a spectral convolution is packed F32, BF16 or int8 for channels a multiple of 16");
    }
    return c;
}

}  // namespace

void Products::spectral_unit(float * x, int64_t t, const ResidualUnit & u) const {
    using namespace spectral;
    const Packed & w2 = *u.conv2;
    const int64_t c = spectral_channels(u.spectrum), d = u.dilation;
    if (w2.k != 1 || w2.in != c || w2.out != c) {
        throw std::logic_error("a spectral residual unit's conv2 is not a linear layer back to its input");
    }
    const Blocks blocks{t, d};
    struct Group {
        int64_t p, s0, s1;
    };
    std::vector<Group> groups;
    for (int64_t p = 0; p < d; p++) {
        const int64_t frames = blocks.frames(p);
        for (int64_t s0 = 0; s0 < frames; s0 += kGroupBlocks * kStep) {
            groups.push_back({p, s0, std::min(frames, s0 + kGroupBlocks * kStep)});
        }
    }
    std::vector<float> halo(groups.size() * 2 * kReach * (size_t) c);
    for (size_t i = 0; i < groups.size(); i++) {
        const Group & g = groups[i];
        for (int64_t k = 0; k < 2 * kReach; k++) {
            const int64_t s = k < kReach ? g.s0 - kReach + k : g.s1 + k - kReach;
            if (s >= 0 && s < blocks.frames(g.p)) {
                std::memcpy(&halo[(i * 2 * kReach + k) * c], x + (s * d + g.p) * c, (size_t) c * 4);
            }
        }
    }
    parallel_for((int64_t) groups.size(), [&](int64_t i) {
        const Group & g = groups[(size_t) i];
        const int64_t frames = blocks.frames(g.p), n = g.s1 - g.s0;
        const float * near = &halo[(size_t) i * 2 * kReach * c];
        auto row = [&](int64_t s) -> const float * {
            if (s < 0 || s >= frames) return nullptr;
            if (s < g.s0) return near + (s - g.s0 + kReach) * c;
            if (s >= g.s1) return near + (kReach + s - g.s1) * c;
            return x + (s * d + g.p) * c;
        };
        float * h = t_spec_h.get(n * c);
        spectral_rows(*this, u.spectrum, c, g.s0, g.s1, row, &u.snake1, u.bias1, h);
        const int64_t rb = row_bytes(w2);
        uint8_t * in = t_spec_u8b.get(n * rb);
        float * scales = t_spec_scales.get(n);
        float * tmp = t_spec_tmp.get(c);
        for (int64_t r = 0; r < n; r++) {
            if (rounds_input(w2)) {
                snake_round_row(w2, h + r * c, u.snake2, tmp,
                                w2.format == Format::BF16 ? reinterpret_cast<uint16_t *>(in + r * rb) : nullptr,
                                w2.format == Format::Int8 ? in + r * rb : nullptr, vnni, scales + r);
            } else {
                snake_row(h + r * c, reinterpret_cast<float *>(in + r * rb), c, u.snake2);
            }
        }
        float * a = t_spec_a.get(n * c);
        const std::vector<uint8_t> zeros((size_t) rb, 0);
        const float zero_scale = 0.0f;
        Product q{a, c, n, &w2, u.bias2, w2.format == Format::Int8 ? scales : nullptr, {{in, 0, 0, n, 0}}, 1};
        run_rows(q, 0, n, 0, output_tiles(w2), zeros.data(), &zero_scale);
        for (int64_t r = 0; r < n; r++) {
            float * xr = x + ((g.s0 + r) * d + g.p) * c;
            for (int64_t k = 0; k < c; k += 8) {
                _mm256_storeu_ps(xr + k, _mm256_add_ps(_mm256_loadu_ps(xr + k), _mm256_loadu_ps(a + r * c + k)));
            }
        }
    });
}

void Products::conv1d_spectral(const float * x, int64_t t, const Packed * bins, const float * bias, int64_t dilation,
                               float * y) const {
    using namespace spectral;
    const int64_t c = spectral_channels(bins), d = dilation;
    const Blocks blocks{t, d};
    std::vector<std::pair<int64_t, int64_t>> groups;
    for (int64_t p = 0; p < d; p++) {
        for (int64_t s0 = 0; s0 < blocks.frames(p); s0 += kGroupBlocks * kStep) groups.push_back({p, s0});
    }
    parallel_for((int64_t) groups.size(), [&](int64_t i) {
        const int64_t p = groups[(size_t) i].first, s0 = groups[(size_t) i].second;
        const int64_t frames = blocks.frames(p), s1 = std::min(frames, s0 + kGroupBlocks * kStep);
        auto row = [&](int64_t s) -> const float * { return s >= 0 && s < frames ? x + (s * d + p) * c : nullptr; };
        float * h = t_spec_h.get((s1 - s0) * c);
        spectral_rows(*this, bins, c, s0, s1, row, nullptr, bias, h);
        for (int64_t s = s0; s < s1; s++) std::memcpy(y + (s * d + p) * c, h + (s - s0) * c, (size_t) c * 4);
    });
}

void release_spectral_scratch() {
    t_spec_local = {};
    t_spec_scales = {};
    t_spec_y = {};
    t_spec_h = {};
    t_spec_a = {};
    t_spec_tmp = {};
    t_spec_u8 = {};
    t_spec_u8b = {};
}

}  // namespace irodori::avx2
