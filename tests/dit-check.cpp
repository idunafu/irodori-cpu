// Checks the DiT and the sampler against the official implementation on dumps of speech.cpp's
// reference/irodori-tts-v5/dump.py, from the dump's conditions (text, text without tags, speaker, voice caption, style
// and the speaker's noise): the time condition, the branches of each step and the DiT's output for each against the
// official's, the velocity after the guidance from the official latent before it, the blocks of the first step, and the
// latent sampled from the dump's noise through every step.
// IRODORI_KERNELS=plain runs the plain kernels, IRODORI_PRECISION=bf16 or int8 that precision.
//
// usage: dit-check <model.gguf> <dump dir>...

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#include "bounds.h"
#include "dit.h"
#include "meta.h"
#include "npy.h"
#include "sampler.h"

using namespace irodori;

namespace {

/** The rows and their count of a condition the dump holds, or none. */
void condition(const std::string & path, std::vector<float> & rows, int64_t & tokens) {
    if (!std::filesystem::exists(path)) return;
    const Npy n = read_npy(path);
    rows = n.data;
    tokens = n.shape[0];
}

// MF's dumps have only one branch. Batch different lengths of context to catch a branch overwriting another's
// latent keys, even when the first branch's conditions extend past all the others.
bool check_branches(Dit & dit, const Dit::Prepared & p, const std::vector<float> & x, int64_t frames, float t, float delta) {
    std::vector<Branch> branches(3);
    branches[1].text = false;
    branches[2].speaker = Branch::Speaker::Left;
    branches[2].style = false;
    const SpeakerScale scale{0.75f, 2};
    const int64_t n = std::min<int64_t>(frames, 5);
    const std::vector<float> input(x.begin(), x.begin() + n * (x.size() / frames));
    const auto batch = dit.velocity(input, n, t, delta, p, branches, scale);
    for (size_t i = 0; i < branches.size(); i++) {
        const auto one = dit.velocity(input, n, t, delta, p, {branches[i]}, scale);
        if (!std::equal(one.begin(), one.end(), batch.begin() + i * one.size())) {
            std::printf("  branch %zu differs from its separate pass\n", i);
            return false;
        }
    }
    return true;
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
        Dit dit(model, kernels);
        Sampler sampler(dit, model);
        std::printf("loaded the DiT in %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        bool ok = true;
        for (int a = 2; a < argc; a++) {
            const std::string dir = argv[a];
            const Meta meta(dir);
            Conditions c;
            condition(dir + "/text_state.npy", c.text, c.text_tokens);
            condition(dir + "/untagged_state.npy", c.untagged, c.untagged_tokens);
            condition(dir + "/speaker_state.npy", c.speaker, c.speaker_tokens);
            condition(dir + "/caption_state.npy", c.caption, c.caption_tokens);
            condition(dir + "/style_state.npy", c.style, c.style_tokens);
            // The guidance as the runtime runs it for the conditions the request has.
            const Guidance g = dit.meanflow() ? Guidance{}
                                              : sampler.check(guidance_of(sampler.guidance(), meta.options()), (int) meta.number("steps"),
                                                              {c.speaker_tokens > 0, c.caption_tokens > 0, c.style_tokens > 0, c.untagged_tokens > 0});
            if (g.speaker_noise) {
                c.speaker_noise = speaker_noise(read_npy(dir + "/speaker_noise.npy").data, c.speaker);
                const Npy official = read_npy(dir + "/speaker_uncond.npy");
                std::printf("  speaker noise SNR %6.1f dB\n", snr(c.speaker_noise.data(), official.data.data(), official.data.size()));
            }
            const bool tags = c.untagged_tokens > 0;
            const Npy noise = read_npy(dir + "/noise.npy"), ts = read_npy(dir + "/dit_t.npy"), conds = read_npy(dir + "/dit_cond.npy");
            const Npy xs = read_npy(dir + "/dit_x.npy"), vs = read_npy(dir + "/dit_velocity.npy");
            const Npy deltas = dit.meanflow() ? read_npy(dir + "/dit_delta.npy") : Npy{};
            const Npy outs = std::filesystem::exists(dir + "/dit_branches.npy") ? read_npy(dir + "/dit_branches.npy") : Npy{};
            const int64_t s = noise.shape[0], steps = ts.shape[0];
            const size_t n = (size_t) (s * noise.shape[1]);
            std::printf("%s: %lld frames, %lld text, %lld untagged, %lld speaker, %lld caption and %lld style tokens, %lld steps\n", dir.c_str(),
                        (long long) s, (long long) c.text_tokens, (long long) c.untagged_tokens, (long long) c.speaker_tokens,
                        (long long) c.caption_tokens, (long long) c.style_tokens, (long long) steps);
            const Dit::Prepared p = dit.prepare(c);
            // The schedule the official run took, which the sampler's own must give.
            std::vector<float> times(ts.data.begin(), ts.data.end());
            times.push_back(0.0f);
            const std::vector<float> ours = sampler.schedule((int) steps, g.sway);
            double schedule_error = 0;
            for (int64_t k = 0; k < steps; k++) schedule_error = std::max(schedule_error, (double) std::fabs(ours[(size_t) k] - times[(size_t) k]));
            std::printf("  schedule: largest difference %.2e\n", schedule_error);
            ok = ok && schedule_error < 1e-6;

            const Npy blocks = std::filesystem::exists(dir + "/dit_step0_blocks.npy") ? read_npy(dir + "/dit_step0_blocks.npy") : Npy{};
            double worst = INFINITY, worst_branch = INFINITY, seconds = 0;
            size_t row = 0;
            for (int64_t k = 0; k < steps; k++) {
                const float t = times[(size_t) k], delta = dit.meanflow() ? deltas.data[(size_t) k] : times[(size_t) k] - times[(size_t) k + 1];
                const std::vector<float> cond = dit.condition(t, delta);
                const double dc = snr(cond.data(), conds.data.data() + k * cond.size(), cond.size());
                const std::vector<float> x(k == 0 ? noise.data.begin() : xs.data.begin() + (k - 1) * n,
                                           k == 0 ? noise.data.end() : xs.data.begin() + k * n);
                if (k == 0 && dit.meanflow() && s > 0) ok = check_branches(dit, p, x, s, t, delta) && ok;
                std::vector<float> truncated = x;
                if (k == 0 && g.truncation) {
                    for (float & v : truncated) v *= *g.truncation;
                }
                std::vector<float> out;
                t0 = std::chrono::steady_clock::now();
                const std::vector<float> v = sampler.velocity(p, truncated, s, times, (int) k, g, tags, &out);
                seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                const size_t branches = out.size() / n;
                if (k == 0 && !blocks.data.empty()) {
                    // The first step's blocks, recomputed with a callback. dit_step0_blocks holds the branches of the
                    // official's first call of the DiT: every branch of the batch, or under alternating guidance the
                    // branch with every condition alone, which comes first in both.
                    const std::vector<Branch> b = sampler.branches(0, t, g, tags);
                    const size_t official = blocks.data.size() / (size_t) blocks.shape[0];
                    dit.velocity(truncated, s, t, delta, p, b, sampler.speaker_scale(g, times, 0), [&](int i, const std::vector<float> & h) {
                        const size_t compared = std::min(h.size(), official);
                        if (i == 0 || i == 11) std::printf("  step 0, block %2d: SNR %6.1f dB\n", i, snr(h.data(), blocks.data.data() + i * official, compared));
                    });
                }
                std::string per_branch;
                if (branches > 1) {
                    if (outs.data.size() < (row + branches) * n) throw std::runtime_error("the dump has fewer guided branches than the sampler ran");
                    for (size_t b = 0; b < branches; b++, row++) {
                        const double d = snr(out.data() + b * n, outs.data.data() + row * n, n);
                        worst_branch = std::min(worst_branch, d);
                        char text[16];
                        std::snprintf(text, sizeof text, " %.1f", d);
                        per_branch += text;
                    }
                }
                const double dv = snr(v.data(), vs.data.data() + k * n, n);
                worst = std::min(worst, dv);
                std::printf("  step %lld (t %.4f): condition %6.1f dB, %zu branches%s%s, velocity %6.1f dB\n", (long long) k, t, dc, branches,
                            branches > 1 ? " at" : "", per_branch.c_str(), dv);
            }
            if (!outs.data.empty() && row * n != outs.data.size()) {
                std::printf("  the sampler ran %zu guided branches and the official %zu\n", row, outs.data.size() / n);
                ok = false;
            }
            const std::vector<float> x = sampler.sample(p, noise.data, s, (int) steps, g, tags);
            const double dx = snr(x.data(), xs.data.data() + (steps - 1) * n, n);
            std::printf("  sampled latent SNR %6.1f dB; %.3f s per step\n", dx, seconds / steps);
            // A wrong operation gives a few dB (speech.cpp's irodori-dit-check, whose bounds these are); strong guidance
            // amplifies the rounding of its branches, which speech.cpp bounds at 10 dB for the latent.
            const Bounds bound = bounds_for(kernels.precision, model);
            ok = ok && worst > bound.velocity && (outs.data.empty() || worst_branch > bound.branch) && dx > bound.latent;
        }
        std::printf(ok ? "ok\n" : "FAILED\n");
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
