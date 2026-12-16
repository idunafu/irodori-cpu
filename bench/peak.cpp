// The host's peak on 1 to N threads: float32 FMA, the BF16 dot product (vdpbf16ps) and the VNNI one (vpdpbusd) on
// 512-bit (or 256-bit AVX2 / AVX-VNNI) registers, and the bandwidth of reading memory far larger than the caches.
// One JSON line per thread count:
//
//   peak [--avx2] [threads]
//
// An FMA is 2 operations per lane (16 on AVX-512, 8 on AVX2); vdpbf16ps 4 (32 products summed in pairs into 16 lanes),
// vpdpbusd 8 (64 or 32 byte products summed in fours). Each thread runs 12 independent chains.

#include <cpuid.h>
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

constexpr int kChains = 12;
constexpr int64_t kIters = 20'000'000;

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

template <typename F> double on_threads(int n, F && f) {
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<std::thread> pool;
    for (int i = 0; i < n; i++) {
        pool.emplace_back([&, i] {
            ready++;
            while (!go) {
            }
            f(i);
        });
    }
    while (ready < n) {
    }
    const double t0 = now();
    go = true;
    for (std::thread & t : pool) t.join();
    return now() - t0;
}

volatile float g_sink;

__attribute__((target("avx512f"))) void fma_chains_512() {
    __m512 a[kChains], b = _mm512_set1_ps(0.999f), c = _mm512_set1_ps(1e-7f);
    for (int j = 0; j < kChains; j++) a[j] = _mm512_set1_ps((float) j);
    for (int64_t i = 0; i < kIters; i++) {
        for (int j = 0; j < kChains; j++) a[j] = _mm512_fmadd_ps(a[j], b, c);
    }
    __m512 s = a[0];
    for (int j = 1; j < kChains; j++) s = _mm512_add_ps(s, a[j]);
    g_sink = _mm512_reduce_add_ps(s);
}

__attribute__((target("avx512f,avx512bf16"))) void bf16_chains_512() {
    __m512 a[kChains];
    const __m512bh b = (__m512bh) _mm512_set1_epi16(0x3f80), c = (__m512bh) _mm512_set1_epi16(0x3380);
    for (int j = 0; j < kChains; j++) a[j] = _mm512_set1_ps((float) j);
    for (int64_t i = 0; i < kIters; i++) {
        for (int j = 0; j < kChains; j++) a[j] = _mm512_dpbf16_ps(a[j], b, c);
    }
    __m512 s = a[0];
    for (int j = 1; j < kChains; j++) s = _mm512_add_ps(s, a[j]);
    g_sink = _mm512_reduce_add_ps(s);
}

__attribute__((target("avx512f,avx512vnni"))) void vnni_chains_512() {
    __m512i a[kChains];
    const __m512i b = _mm512_set1_epi8(1), c = _mm512_set1_epi8(-1);
    for (int j = 0; j < kChains; j++) a[j] = _mm512_set1_epi32(j);
    for (int64_t i = 0; i < kIters; i++) {
        for (int j = 0; j < kChains; j++) a[j] = _mm512_dpbusd_epi32(a[j], b, c);
    }
    __m512i s = a[0];
    for (int j = 1; j < kChains; j++) s = _mm512_add_epi32(s, a[j]);
    g_sink = (float) _mm512_reduce_add_epi32(s);
}

__attribute__((target("avx512f"))) float read_sum_512(const float * p, int64_t n) {
    __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    for (int64_t i = 0; i + 64 <= n; i += 64) {
        s0 = _mm512_add_ps(s0, _mm512_loadu_ps(p + i));
        s1 = _mm512_add_ps(s1, _mm512_loadu_ps(p + i + 16));
        s2 = _mm512_add_ps(s2, _mm512_loadu_ps(p + i + 32));
        s3 = _mm512_add_ps(s3, _mm512_loadu_ps(p + i + 48));
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
}

__attribute__((target("avx2,fma"))) void fma_chains_256() {
    __m256 a[kChains], b = _mm256_set1_ps(0.999f), c = _mm256_set1_ps(1e-7f);
    for (int j = 0; j < kChains; j++) a[j] = _mm256_set1_ps((float) j);
    for (int64_t i = 0; i < kIters; i++) {
        for (int j = 0; j < kChains; j++) a[j] = _mm256_fmadd_ps(a[j], b, c);
    }
    __m256 s = a[0];
    for (int j = 1; j < kChains; j++) s = _mm256_add_ps(s, a[j]);
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    lo = _mm_add_ps(lo, _mm_movehdup_ps(lo));
    g_sink = _mm_cvtss_f32(_mm_add_ss(lo, _mm_movehl_ps(lo, lo)));
}

#if defined(IRODORI_HAVE_AVX_VNNI)
__attribute__((target("avx2,avxvnni"))) void vnni_chains_256() {
    __m256i a[kChains];
    const __m256i b = _mm256_set1_epi8(1), c = _mm256_set1_epi8(-1);
    for (int j = 0; j < kChains; j++) a[j] = _mm256_set1_epi32(j);
    for (int64_t i = 0; i < kIters; i++) {
        for (int j = 0; j < kChains; j++) a[j] = _mm256_dpbusd_avx_epi32(a[j], b, c);
    }
    __m256i s = a[0];
    for (int j = 1; j < kChains; j++) s = _mm256_add_epi32(s, a[j]);
    g_sink = (float) _mm256_cvtsi256_si32(s);
}
#endif

__attribute__((target("avx2"))) float read_sum_256(const float * p, int64_t n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    for (int64_t i = 0; i + 32 <= n; i += 32) {
        s0 = _mm256_add_ps(s0, _mm256_loadu_ps(p + i));
        s1 = _mm256_add_ps(s1, _mm256_loadu_ps(p + i + 8));
        s2 = _mm256_add_ps(s2, _mm256_loadu_ps(p + i + 16));
        s3 = _mm256_add_ps(s3, _mm256_loadu_ps(p + i + 24));
    }
    __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    lo = _mm_add_ps(lo, _mm_movehdup_ps(lo));
    return _mm_cvtss_f32(_mm_add_ss(lo, _mm_movehl_ps(lo, lo)));
}

bool cpu_has_avx_vnni() {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid_count(7, 1, &eax, &ebx, &ecx, &edx)) return false;
    return (eax & (1u << 4)) != 0;
}

}  // namespace

int main(int argc, char ** argv) {
    bool force_avx2 = false;
    int arg = 1;
    if (arg < argc && std::strcmp(argv[arg], "--avx2") == 0) {
        force_avx2 = true;
        arg++;
    }
    const int most = arg < argc ? std::atoi(argv[arg]) : (int) std::thread::hardware_concurrency();
    __builtin_cpu_init();
    const bool use_512 = !force_avx2 && __builtin_cpu_supports("avx512f");
    const bool use_avx2 = !use_512 && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (!use_512 && !use_avx2) {
        std::fprintf(stderr, "the CPU lacks AVX-512F and AVX2+FMA\n");
        return 1;
    }
    const bool bf16 = use_512 && __builtin_cpu_supports("avx512bf16");
    const bool vnni512 = use_512 && __builtin_cpu_supports("avx512vnni");
#if defined(IRODORI_HAVE_AVX_VNNI)
    const bool vnni256 = use_avx2 && cpu_has_avx_vnni();
#else
    const bool vnni256 = false;
#endif
    // 1 GiB, read 4 times by each thread's share.
    const int64_t n = (int64_t) 1 << 28;
    std::vector<float> memory((size_t) n, 1.0f);
    std::vector<int> counts;
    for (int t = 1; t < most; t *= 2) counts.push_back(t);
    counts.push_back(most);
    for (int threads : counts) {
        const double ops = (double) threads * kIters * kChains * (use_512 ? 16 : 8);
        const double fma = 2 * ops / on_threads(threads, [&](int) { use_512 ? fma_chains_512() : fma_chains_256(); }) / 1e9;
        const double dp = bf16 ? 4 * ops / on_threads(threads, [](int) { bf16_chains_512(); }) / 1e9 : 0;
        double vn = 0;
        if (vnni512) {
            vn = 8 * ops / on_threads(threads, [](int) { vnni_chains_512(); }) / 1e9;
        } else if (vnni256) {
#if defined(IRODORI_HAVE_AVX_VNNI)
            vn = 8 * ops / on_threads(threads, [](int) { vnni_chains_256(); }) / 1e9;
#endif
        }
        const int64_t share = n / threads;
        const double read = on_threads(threads, [&](int i) {
            float s = 0;
            for (int pass = 0; pass < 4; pass++) {
                // Else the compiler reads once for the four passes, which give the same sum.
                asm volatile("" ::: "memory");
                s += use_512 ? read_sum_512(memory.data() + i * share, share) : read_sum_256(memory.data() + i * share, share);
            }
            g_sink = s;
        });
        std::printf("{\"isa\":\"%s\",\"threads\":%d,\"fma_f32_gflops\":%.1f,\"dpbf16_gflops\":%.1f,\"vnni_gops\":%.1f,\"read_gbps\":%.1f}\n",
                    use_512 ? "avx512" : "avx2", threads, fma, dp, vn, 4.0 * n * sizeof(float) / read / 1e9);
    }
}
