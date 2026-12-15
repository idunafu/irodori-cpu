// Checks the codec decoder against the official implementation on dumps of speech.cpp's
// reference/irodori-tts-v5/dump.py: the final latent (dit_x's last step) in, each stage whose dump is there and the
// samples out. Then it times a decode without the checks. IRODORI_KERNELS=plain runs the plain kernels, IRODORI_PRECISION=bf16 or int8 that precision.
//
// usage: codec-check <model.gguf> <dump dir>...

#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#include "bounds.h"
#include "codec.h"
#include "npy.h"

using namespace irodori;

namespace {

struct Diff {
    double snr_db, max_abs;
};

// `ours` is [T, C] time-major and `official` [C, T], as the dumps hold the stages, or both are flat when c is 1.
Diff compare(const std::vector<float> & ours, const std::vector<float> & official, int64_t t, int64_t c) {
    if (ours.size() != official.size()) throw std::runtime_error("the sizes differ");
    double signal = 0, noise = 0, max_abs = 0;
    for (int64_t n = 0; n < t; n++) {
        for (int64_t i = 0; i < c; i++) {
            const double r = official[(size_t) (i * t + n)], e = ours[(size_t) (n * c + i)] - r;
            signal += r * r;
            noise += e * e;
            max_abs = std::max(max_abs, std::fabs(e));
        }
    }
    return {noise == 0 ? INFINITY : 10 * std::log10(signal / noise), max_abs};
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <dump dir>...\n", argv[0]);
        return 2;
    }
    try {
        const char * why = nullptr;
        const Kernels kernels = kernels_from_env(&why);
        std::printf("kernels: %s (%s), %s, %d threads\n", kernels.name, why, precision_name(kernels.precision), threads());
        const Gguf model(argv[1]);
        auto t0 = std::chrono::steady_clock::now();
        const Codec codec(model, kernels);
        std::printf("loaded the codec in %.2f s\n", seconds_since(t0));
        bool ok = true;
        for (int a = 2; a < argc; a++) {
            const std::string dir = argv[a];
            const Npy xs = read_npy(dir + "/dit_x.npy");
            if (xs.shape.size() != 3 || xs.shape[2] != codec.latent_dim()) throw std::runtime_error(dir + "/dit_x.npy is not [steps, S, latent]");
            const size_t n = (size_t) (xs.shape[1] * xs.shape[2]);
            const std::vector<float> latent(xs.data.end() - (ptrdiff_t) n, xs.data.end());
            std::printf("%s: %lld frames\n", dir.c_str(), (long long) xs.shape[1]);
            const std::vector<float> samples = codec.decode(latent, [&](const std::string & name, const float * x, int64_t t, int64_t c) {
                const std::string path = dir + "/" + name + ".npy";
                if (!std::filesystem::exists(path)) return;
                const Diff d = compare(std::vector<float>(x, x + t * c), read_npy(path).data, t, c);
                std::printf("  %-16s SNR %6.1f dB, max |diff| %.2e\n", name.c_str(), d.snr_db, d.max_abs);
            });
            const Diff d = compare(samples, read_npy(dir + "/wav.npy").data, (int64_t) samples.size(), 1);
            std::printf("  %-16s SNR %6.1f dB, max |diff| %.2e\n", "samples", d.snr_db, d.max_abs);
            // speech.cpp's decoder on the CPU in F32 reached 119 dB against these dumps (its irodori-codec-check).
            ok = ok && d.snr_db > bounds_for(kernels.precision, model).codec;
            t0 = std::chrono::steady_clock::now();
            const std::vector<float> chunked = codec.decode(latent);
            const double seconds = seconds_since(t0), audio = (double) samples.size() / codec.sample_rate();
            std::printf("  decoded %.2f s of audio in %.3f s: %.3f s per second of audio\n", audio, seconds, seconds / audio);
            // Without a stage to report, the decoder runs its last layers in time chunks, which must give the samples
            // of the whole layers to the bit, the first frames of a sentence and its very short beginnings included.
            for (const int64_t frames : {(int64_t) 1, (int64_t) 2, (int64_t) 7, xs.shape[1]}) {
                if (frames > xs.shape[1]) continue;
                const std::vector<float> part(latent.begin(), latent.begin() + frames * codec.latent_dim());
                const bool all = frames == xs.shape[1];
                const std::vector<float> whole = all ? samples : codec.decode(part, [](const std::string &, const float *, int64_t, int64_t) {});
                const std::vector<float> pieces = all ? chunked : codec.decode(part);
                const bool same = whole.size() == pieces.size() && std::memcmp(whole.data(), pieces.data(), whole.size() * sizeof(float)) == 0;
                if (!same) std::printf("  the chunked decoder differs from the whole layers on %lld frames\n", (long long) frames);
                ok = ok && same;
            }
            for (const int64_t step : {(int64_t) 1, (int64_t) 7, (int64_t) 16}) {
                std::vector<float> ranged;
                ranged.reserve(samples.size());
                for (int64_t f = 0; f < xs.shape[1]; f += step) {
                    const std::vector<float> p = codec.decode_range(latent, f, std::min(xs.shape[1], f + step));
                    ranged.insert(ranged.end(), p.begin(), p.end());
                }
                const bool same = ranged.size() == samples.size() && std::memcmp(ranged.data(), samples.data(), samples.size() * sizeof(float)) == 0;
                if (!same) std::printf("  decode_range(step=%lld) differs from whole decode\n", (long long) step);
                ok = ok && same;
            }
        }
        std::printf(ok ? "ok\n" : "FAILED\n");
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
