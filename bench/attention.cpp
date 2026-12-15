// The DiT's attention in isolation, without a model. One JSON line per sequence length.
//   build/attention-bench [threads]

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "kernels.h"

using namespace irodori;

int main(int argc, char ** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 4;
    if (n < 1 || argc > 2) {
        std::fprintf(stderr, "usage: %s [threads]\n", argv[0]);
        return 2;
    }
    set_threads(n);
    const char * why = nullptr;
    const char * forced = std::getenv("IRODORI_KERNELS");
    const Kernels k = (forced && forced[0] != '\0') ? select_kernels_by_name(forced, Precision::F32, &why)
                                                    : select_kernels(Precision::F32, &why);
    std::fprintf(stderr, "kernels: %s (%s), f32, %d threads\n", k.name, why, threads());
    constexpr int heads = 20, dim = 64, width = heads * dim, repeats = 75;
    std::mt19937 g(0);
    std::normal_distribution<float> unit(0.0f, 1.0f);
    for (int queries : {137, 345, 600}) {
        const int keys = queries + 91;  // text and speaker tokens in addition to the latent
        std::vector<float> q(queries * width), key(keys * width), value(keys * width), y(q.size());
        for (auto * a : {&q, &key, &value}) {
            for (float & x : *a) x = unit(g);
        }
        const KvSegment seg{key.data(), value.data(), keys, 1.0f};
        auto run = [&] {
            k.attention(q.data(), queries, &seg, 1, heads, dim, 1.0f / std::sqrt((float) dim), y.data());
        };
        run();
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; i++) run();
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / repeats;
        const double ops = 4.0 * queries * keys * width;
        std::printf("{\"threads\":%d,\"queries\":%d,\"keys\":%d,\"ms\":%.4f,\"gflops\":%.1f}\n",
                    threads(), queries, keys, 1000 * seconds, ops / seconds / 1e9);
    }
}
