// Mean times for one warm DiT step or decoder pass on fixed synthetic inputs, grouped by operation and shape.
//   IRODORI_PRECISION=f32 build/stage-profile <model.gguf> dit|codec [threads [frames [repeats]]]
// The wrappers time whole calls on the caller's thread, including the wait for the last worker.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#include "codec.h"
#include "dit.h"

using namespace irodori;

namespace {

using Clock = std::chrono::steady_clock;

struct Timing {
    int calls = 0;
    double seconds = 0;
    double macs = 0;
};

Kernels original;
std::mutex timings_mu;
std::map<std::string, Timing> timings;

void record(const std::string & name, double seconds, double macs = 0) {
    std::lock_guard<std::mutex> lock(timings_mu);
    Timing & t = timings[name];
    t.calls++;
    t.seconds += seconds;
    t.macs += macs;
}

double elapsed(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

std::string shape(const char * op, const Packed & w) {
    return op + std::to_string(w.in) + "x" + std::to_string(w.out) + " k" + std::to_string(w.k);
}

Kernels instrument() {
    Kernels k = original;
    k.conv1d = [](auto x, auto t, auto & w, auto b, auto d, auto y) {
        const auto start = Clock::now();
        original.conv1d(x, t, w, b, d, y);
        const double seconds = elapsed(start);
        record(shape(w.k == 1 ? "linear " : "conv ", w), seconds, (double) t * w.in * w.out * w.k);
    };
    k.linear_group = [](auto x, auto t, auto outs, auto n, auto mod, auto work) {
        const auto start = Clock::now();
        original.linear_group(x, t, outs, n, mod, work);
        const double seconds = elapsed(start);
        if (n <= 0) return;
        double macs = 0;
        int64_t out_total = 0;
        for (int i = 0; i < n; i++) {
            macs += (double) t * outs[i].w->in * outs[i].w->out;
            out_total += outs[i].w->out;
        }
        const std::string tag = mod ? "mod_group " : "group ";
        record(tag + std::to_string(n) + "x " + std::to_string(outs[0].w->in) + "x" + std::to_string(out_total), seconds, macs);
    };
    k.snake_conv_transpose = [](auto x, auto t, auto & s, auto work, auto & w, auto b, auto stride, auto y) {
        const auto start = Clock::now();
        original.snake_conv_transpose(x, t, s, work, w, b, stride, y);
        const double seconds = elapsed(start);
        record(shape("up ", w), seconds, (double) t * w.in * w.out * w.k);
    };
    k.residual_units = [](auto x, auto t, auto units, auto n, auto work) {
        const auto start = Clock::now();
        float * result = original.residual_units(x, t, units, n, work);
        const double seconds = elapsed(start);
        double macs = 0;
        for (int i = 0; i < n; i++) {
            for (const Packed * w : {units[i].conv1, units[i].conv2}) macs += (double) t * w->in * w->out * w->k;
        }
        if (n) record("residual " + std::to_string(units[0].conv1->in), seconds, macs);
        return result;
    };
    k.snake_conv1d = [](auto x, auto t, auto & s, auto work, auto & w, auto b, auto d, auto y) {
        const auto start = Clock::now();
        original.snake_conv1d(x, t, s, work, w, b, d, y);
        const double seconds = elapsed(start);
        record(shape("output ", w), seconds, (double) t * w.in * w.out * w.k);
    };
    k.attention = [](auto q, auto nq, auto segs, auto n_segs, auto h, auto dim, auto scale, auto y) {
        const auto start = Clock::now();
        original.attention(q, nq, segs, n_segs, h, dim, scale, y);
        int64_t nk = 0;
        for (int i = 0; i < n_segs; i++) nk += segs[i].len;
        record("attention", elapsed(start), 2.0 * nq * nk * h * dim);
    };
    k.swiglu = [](auto a, auto b, auto n) {
        const auto start = Clock::now();
        original.swiglu(a, b, n);
        record("swiglu", elapsed(start));
    };
    k.sigmoid_gate = [](auto y, auto g, auto n) {
        const auto start = Clock::now();
        original.sigmoid_gate(y, g, n);
        record("sigmoid_gate", elapsed(start));
    };
    k.rms_norm_modulate = [](auto x, auto rows, auto dim, auto eps, auto shift, auto scale, auto y) {
        const auto start = Clock::now();
        original.rms_norm_modulate(x, rows, dim, eps, shift, scale, y);
        record("rms_norm_modulate", elapsed(start));
    };
    k.qk_norm_rope = [](auto q, auto kv, auto rows, auto frames, auto heads, auto rope_heads, auto dim, auto eps,
                        auto qw, auto kw, auto rope) {
        const auto start = Clock::now();
        original.qk_norm_rope(q, kv, rows, frames, heads, rope_heads, dim, eps, qw, kw, rope);
        record("qk_norm_rope", elapsed(start));
    };
    k.add_gated = [](auto x, auto d, auto gate, auto rows, auto dim) {
        const auto start = Clock::now();
        original.add_gated(x, d, gate, rows, dim);
        record("add_gated", elapsed(start));
    };
    k.tanh = [](auto x, auto n) {
        const auto start = Clock::now();
        original.tanh(x, n);
        record("tanh", elapsed(start));
    };
    return k;
}

template <typename F> void measure(int repeats, F run) {
    run();
    timings.clear();
    const auto start = Clock::now();
    for (int i = 0; i < repeats; i++) run();
    const double total = elapsed(start);
    double other = total;
    for (const auto & [name, t] : timings) {
        other -= t.seconds;
        std::printf("{\"operation\":\"%s\",\"calls\":%d,\"ms\":%.4f,\"percent\":%.2f",
                    name.c_str(), t.calls / repeats, 1000 * t.seconds / repeats, 100 * t.seconds / total);
        if (t.macs && t.seconds > 0) std::printf(",\"gops\":%.1f", 2e-9 * t.macs / t.seconds);
        std::puts("}");
    }
    std::printf("{\"other_ms\":%.4f,\"total_ms\":%.4f}\n", 1000 * other / repeats, 1000 * total / repeats);
}

}  // namespace

int main(int argc, char ** argv) {
    const std::string stage = argc > 2 ? argv[2] : "";
    const int workers = argc > 3 ? std::atoi(argv[3]) : 4;
    const int frames = argc > 4 ? std::atoi(argv[4]) : (stage == "dit" ? 240 : 96);
    const int repeats = argc > 5 ? std::atoi(argv[5]) : 5;
    if (argc > 6 || (stage != "dit" && stage != "codec") || workers < 1 || frames < 1 || repeats < 1) {
        std::fprintf(stderr, "usage: %s <model.gguf> dit|codec [threads [frames [repeats]]]\n", argv[0]);
        return 2;
    }
    try {
        set_threads(workers);
        const char * why = nullptr;
        original = kernels_from_env(&why);
        std::fprintf(stderr, "kernels: %s (%s), %s, %d threads, %d frames, %d repeats\n", original.name, why,
                     precision_name(original.precision), threads(), frames, repeats);
        const Kernels k = instrument();
        const Gguf model(argv[1]);
        std::vector<float> x((size_t) frames * model.u64("irodori-tts.latent_dim"));
        std::mt19937 g(5);
        std::normal_distribution<float> unit;
        for (float & v : x) v = unit(g);
        if (stage == "codec") {
            Codec codec(model, k);
            measure(repeats, [&] { codec.decode(x); });
        } else {
            Dit dit(model, k);
            Conditions c;
            c.text_tokens = 30;
            c.speaker_tokens = 67;
            c.text.resize(c.text_tokens * 512, 0.04f);
            c.speaker.resize(c.speaker_tokens * 768, 0.08f);
            const auto prepared = dit.prepare(c);
            const std::vector<Branch> branches(1);
            measure(repeats, [&] { dit.velocity(x, frames, 1.0f, 0.25f, prepared, branches); });
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
