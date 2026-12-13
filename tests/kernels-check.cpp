// Checks the fastest kernels this CPU runs against the plain ones, at every precision and from every weight type:
// random weights and inputs through a linear layer, a dilated convolution and a transposed one. int8 must agree to the
// bit, since both add the same integer sums in the same order; float32, half and BF16 only to their summation order's
// rounding, since the plain kernels sum in another order. The codec's residual units, which the fastest kernels fuse,
// must give their parts' values to the bit in the same set. Attention runs in float32 at every precision.
//
// usage: kernels-check

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "kernels.h"
#include "numeric.h"

using namespace irodori;

namespace {

double snr(const std::vector<float> & a, const std::vector<float> & b) {
    double signal = 0, noise = 0;
    for (size_t i = 0; i < a.size(); i++) {
        signal += (double) b[i] * b[i];
        noise += (double) (a[i] - b[i]) * (a[i] - b[i]);
    }
    return noise == 0 ? INFINITY : 10 * std::log10(signal / noise);
}

/** A weight of `type` with values of about unit size, ne = [in, out, k], and the storage that holds it. */
struct Weight {
    std::vector<float> f32;
    std::vector<uint16_t> f16;
    std::vector<Q8Block> q8;
    Source source;
};

Weight weight(DType type, int64_t in, int64_t out, int64_t k, std::mt19937 & g) {
    std::normal_distribution<float> d(0.0f, 1.0f / std::sqrt((float) (in * k)));
    Weight w;
    w.f32.resize((size_t) (in * out * k));
    for (float & v : w.f32) v = d(g);
    w.source = {type, w.f32.data(), in, out, k};
    if (type == DType::F16) {
        for (float v : w.f32) w.f16.push_back(f16_bits(v));
        w.source.data = w.f16.data();
    } else if (type == DType::Q8_0) {
        for (size_t at = 0; at < w.f32.size(); at += kQ8Block) {
            Q8Block b;
            const float scale = quantize(&w.f32[at], kQ8Block, b.q);
            b.d = f16_bits(scale);
            w.q8.push_back(b);
        }
        w.source.data = w.q8.data();
    }
    return w;
}

bool check_attention(const Kernels & fast, const Kernels & plain) {
    std::mt19937 g(11);
    std::normal_distribution<float> unit(0.0f, 1.0f);
    constexpr int64_t heads = 3;
    bool ok = true;
    for (int64_t dim = 16; dim <= 128; dim += 16) {
        const int64_t width = heads * dim;
        double worst = INFINITY;
        // Shrinking the final block must not let the previous call's keys into the softmax.
        for (auto [nq, nk] : {std::pair{24, 64}, {13, 33}, {12, 32}, {7, 17}, {5, 15}, {1, 1}}) {
            std::vector<float> q(nq * width), k(nk * width), v(nk * width), y(q.size()), ref(q.size());
            for (auto * a : {&q, &k, &v}) {
                for (float & x : *a) x = unit(g);
            }
            const float scale = 1.0f / std::sqrt((float) dim);
            const KvSegment seg{k.data(), v.data(), nk, 1.0f};
            fast.attention(q.data(), nq, &seg, 1, heads, dim, scale, y.data());
            plain.attention(q.data(), nq, &seg, 1, heads, dim, scale, ref.data());
            const double d = snr(y, ref);
            if (!(d >= 100)) {
                std::printf("attention dim %lld, %d queries, %d keys FAILED SNR %.1f dB\n", (long long) dim, nq, nk, d);
                ok = false;
            }
            worst = std::min(worst, d);
        }
        // Multi-segment attention with unaligned segment boundaries and non-unit speaker scaling.
        {
            const int64_t nq = 19, l0 = 7, l1 = 23, l2 = 19;
            std::vector<float> q(nq * width), k0(l0 * width), v0(l0 * width), k1(l1 * width), v1(l1 * width),
                k2(l2 * width), v2(l2 * width), y(q.size()), ref(q.size());
            for (auto * a : {&q, &k0, &v0, &k1, &v1, &k2, &v2}) {
                for (float & x : *a) x = unit(g);
            }
            const KvSegment segs[3] = {{k0.data(), v0.data(), l0, 1.0f}, {k1.data(), v1.data(), l1, 0.75f},
                                       {k2.data(), v2.data(), l2, 1.0f}};
            const float scale = 1.0f / std::sqrt((float) dim);
            fast.attention(q.data(), nq, segs, 3, heads, dim, scale, y.data());
            plain.attention(q.data(), nq, segs, 3, heads, dim, scale, ref.data());
            const double d = snr(y, ref);
            if (!(d >= 100)) {
                std::printf("attention segments dim %lld FAILED SNR %.1f dB\n", (long long) dim, d);
                ok = false;
            }
            worst = std::min(worst, d);
        }
        std::printf("attention dim %lld minimum SNR %.1f dB\n", (long long) dim, worst);
    }
    return ok;
}

}  // namespace

int main() {
    const char * why = nullptr;
    bool ok = true;
    std::mt19937 g(7);
    std::normal_distribution<float> unit(0.0f, 1.0f);
    for (Precision p : {Precision::F32, Precision::BF16, Precision::Int8}) {
        Kernels fast;
        try {
            fast = select_kernels(p, &why);
        } catch (const std::exception & e) {
            std::printf("%s: %s\n", precision_name(p), e.what());
            continue;
        }
        if (std::string(fast.name) == "plain") {
            std::printf("%s: the plain kernels are the fastest here; nothing to compare\n", precision_name(p));
            continue;
        }
        const Kernels & plain = plain_kernels();
        if (p == Precision::F32) ok = check_attention(fast, plain) && ok;
        for (DType type : {DType::F32, DType::F16, DType::Q8_0}) {
            // 65 leaves an unpaired BF16 value, and 33 columns leave a single channel in the last panel.
            struct Shape {
                const char * name;
                int64_t in, out, k, dilation, stride, t;
            };
            for (const Shape & s : {Shape{"linear", 1280, 200, 1, 1, 0, 37}, Shape{"linear", 70, 33, 1, 1, 0, 13},
                                    Shape{"linear odd", 65, 33, 1, 1, 0, 11}, Shape{"conv k7 d3", 96, 64, 7, 3, 0, 50},
                                    Shape{"transposed s4", 96, 48, 8, 0, 4, 21}}) {
                if (type == DType::Q8_0 && (s.in * s.out * s.k) % kQ8Block != 0) continue;
                if (type == DType::Q8_0 && s.in % kQ8Block != 0) continue;
                Weight w = weight(type, s.in, s.out, s.k, g);
                const Format f = format_for(p, type, "weight");
                Packed a, b;
                fast.pack(w.source, f, a);
                plain.pack(w.source, f, b);
                std::vector<float> x((size_t) (s.t * s.in)), bias((size_t) s.out);
                for (float & v : x) v = unit(g);
                for (float & v : bias) v = 0.1f * unit(g);
                const int64_t rows = s.stride ? s.t * s.stride : s.t;
                std::vector<float> ya((size_t) (rows * s.out)), yb(ya.size());
                if (s.stride) {
                    fast.conv_transpose(x.data(), s.t, a, bias.data(), s.stride, ya.data());
                    plain.conv_transpose(x.data(), s.t, b, bias.data(), s.stride, yb.data());
                } else {
                    fast.conv1d(x.data(), s.t, a, bias.data(), s.dilation, ya.data());
                    plain.conv1d(x.data(), s.t, b, bias.data(), s.dilation, yb.data());
                }
                const double d = snr(ya, yb);
                // The summation order alone leaves float32 sums of a thousand products about 120 dB apart; int8's blocks
                // add in the same order in both, but a transposed convolution's taps do not.
                const double bound = f == Format::Int8 && !s.stride ? INFINITY : 100;
                const bool pass = d >= bound;
                ok = ok && pass;
                std::printf("%-5s from %-4s %-14s %s SNR %s\n", precision_name(p), type == DType::F32 ? "F32" : type == DType::F16 ? "F16" : "Q8_0", s.name,
                            pass ? "ok    " : "FAILED", std::isinf(d) ? "equal" : (std::to_string(d) + " dB").c_str());
            }

            // Two units on 250 rows, which the fused units take in chunks of 96, the last one short, the second's input
            // rounded as the first writes its sums.
            const int64_t t = 250, c = 96;
            const Format f = format_for(p, type, "weight");
            std::vector<Weight> ws;
            std::vector<Packed> packed(4);
            std::vector<std::vector<float>> params;
            for (int i = 0; i < 4; i++) {
                ws.push_back(weight(type, c, c, i % 2 ? 1 : 7, g));
                fast.pack(ws.back().source, f, packed[(size_t) i]);
            }
            // alpha, inv_alpha and the bias of each of the four snakes and convolutions.
            for (int i = 0; i < 4; i++) {
                std::vector<float> alpha((size_t) c), inv((size_t) c), bias((size_t) c);
                for (int64_t k = 0; k < c; k++) {
                    alpha[(size_t) k] = 0.5f + std::fabs(unit(g));
                    inv[(size_t) k] = 1.0f / alpha[(size_t) k];
                    bias[(size_t) k] = 0.1f * unit(g);
                }
                params.push_back(alpha);
                params.push_back(inv);
                params.push_back(bias);
            }
            auto snake_of = [&](int i) { return Snake{params[(size_t) (3 * i)].data(), params[(size_t) (3 * i + 1)].data()}; };
            auto bias_of = [&](int i) { return params[(size_t) (3 * i + 2)].data(); };
            const ResidualUnit units[2] = {{snake_of(0), &packed[0], bias_of(0), 3, snake_of(1), &packed[1], bias_of(1)},
                                           {snake_of(2), &packed[2], bias_of(2), 9, snake_of(3), &packed[3], bias_of(3)}};
            std::vector<float> x((size_t) (t * c));
            for (float & v : x) v = unit(g);
            std::vector<float> fused = x, parts = x, work(x.size()), h(x.size()), y(x.size());
            fast.residual_units(fused.data(), t, units, 2, work.data());
            for (const ResidualUnit & u : units) {
                fast.snake_conv1d(parts.data(), t, u.snake1, work.data(), *u.conv1, u.bias1, u.dilation, h.data());
                fast.snake_conv1d(h.data(), t, u.snake2, h.data(), *u.conv2, u.bias2, 1, y.data());
                for (size_t i = 0; i < parts.size(); i++) parts[i] += y[i];
            }
            const bool same = fused == parts;
            ok = ok && same;
            std::printf("%-5s from %-4s %-14s %s\n", precision_name(p), type == DType::F32 ? "F32" : type == DType::F16 ? "F16" : "Q8_0", "residual units",
                        same ? "ok     equal to their parts" : "FAILED not equal to their parts");
        }
    }
    std::printf(ok ? "ok\n" : "FAILED\n");
    return ok ? 0 : 1;
}
