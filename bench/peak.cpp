// The host's peak on 1 to N threads: float32 FMA, the BF16 dot product (vdpbf16ps) and the VNNI one (vpdpbusd) on
// 512-bit registers, and the bandwidth of reading memory far larger than the caches. One JSON line per thread count:
//
//   peak [threads]
//
// An FMA is 2 operations per lane (16 lanes); vdpbf16ps 4 (32 products summed in pairs into 16 lanes), vpdpbusd 8
// (64 byte products summed in fours). Each thread runs 12 independent chains, more than the latency times the ports.

#include <immintrin.h>

#if defined(IRODORI_HAVE_AMX) && defined(__linux__)
#include <cpuid.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

__attribute__((target("avx512f"))) void fma_chains() {
    __m512 a[kChains], b = _mm512_set1_ps(0.999f), c = _mm512_set1_ps(1e-7f);
    for (int j = 0; j < kChains; j++) a[j] = _mm512_set1_ps((float) j);
    for (int64_t i = 0; i < kIters; i++) {
        for (int j = 0; j < kChains; j++) a[j] = _mm512_fmadd_ps(a[j], b, c);
    }
    __m512 s = a[0];
    for (int j = 1; j < kChains; j++) s = _mm512_add_ps(s, a[j]);
    g_sink = _mm512_reduce_add_ps(s);
}

__attribute__((target("avx512f,avx512bf16"))) void bf16_chains() {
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

__attribute__((target("avx512f,avx512vnni"))) void vnni_chains() {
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

__attribute__((target("avx512f"))) float read_sum(const float * p, int64_t n) {
    __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    for (int64_t i = 0; i + 64 <= n; i += 64) {
        s0 = _mm512_add_ps(s0, _mm512_loadu_ps(p + i));
        s1 = _mm512_add_ps(s1, _mm512_loadu_ps(p + i + 16));
        s2 = _mm512_add_ps(s2, _mm512_loadu_ps(p + i + 32));
        s3 = _mm512_add_ps(s3, _mm512_loadu_ps(p + i + 48));
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
}

#if defined(IRODORI_HAVE_AMX) && defined(__linux__)
constexpr int64_t kAmxIters = 1'000'000;

struct alignas(64) TileCfg {
    uint8_t palette_id = 1;
    uint8_t start_row = 0;
    uint8_t reserved[14] = {};
    uint16_t colsb[16] = {};
    uint8_t rows[16] = {};
};

bool enable_amx(bool & has_bf16, bool & has_int8) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    __cpuid(0, eax, ebx, ecx, edx);
    if (eax < 7) return false;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    if ((edx & (1u << 24)) == 0) return false;
    has_bf16 = (edx & (1u << 22)) != 0;
    has_int8 = (edx & (1u << 25)) != 0;
    if (!has_bf16 && !has_int8) return false;
    return syscall(SYS_arch_prctl, 0x1023L, 18L) == 0;
}

__attribute__((target("amx-tile,amx-bf16"))) void amx_bf16_chains() {
    TileCfg cfg;
    for (int i = 0; i < 8; i++) {
        cfg.rows[i] = 16;
        cfg.colsb[i] = 64;
    }
    alignas(64) uint16_t a[16 * 32] = {}, b[16 * 32] = {};
    alignas(64) float c[16 * 16];
    _tile_loadconfig(&cfg);
    _tile_zero(0);
    _tile_zero(1);
    _tile_zero(2);
    _tile_zero(3);
    _tile_loadd(4, a, 64);
    _tile_loadd(5, a, 64);
    _tile_loadd(6, b, 64);
    _tile_loadd(7, b, 64);
    for (int64_t i = 0; i < kAmxIters; i++) {
        _tile_dpbf16ps(0, 4, 6);
        _tile_dpbf16ps(1, 4, 7);
        _tile_dpbf16ps(2, 5, 6);
        _tile_dpbf16ps(3, 5, 7);
    }
    _tile_stored(0, c, 64);
    _tile_release();
    g_sink = c[0];
}

__attribute__((target("amx-tile,amx-int8"))) void amx_int8_chains() {
    TileCfg cfg;
    for (int i = 0; i < 8; i++) {
        cfg.rows[i] = 16;
        cfg.colsb[i] = 64;
    }
    alignas(64) int8_t a[16 * 64] = {}, b[16 * 64] = {};
    alignas(64) int32_t c[16 * 16];
    _tile_loadconfig(&cfg);
    _tile_zero(0);
    _tile_zero(1);
    _tile_zero(2);
    _tile_zero(3);
    _tile_loadd(4, a, 64);
    _tile_loadd(5, a, 64);
    _tile_loadd(6, b, 64);
    _tile_loadd(7, b, 64);
    for (int64_t i = 0; i < kAmxIters; i++) {
        _tile_dpbssd(0, 4, 6);
        _tile_dpbssd(1, 4, 7);
        _tile_dpbssd(2, 5, 6);
        _tile_dpbssd(3, 5, 7);
    }
    _tile_stored(0, c, 64);
    _tile_release();
    g_sink = (float) c[0];
}
#endif

}  // namespace

int main(int argc, char ** argv) {
    const int most = argc > 1 ? std::atoi(argv[1]) : (int) std::thread::hardware_concurrency();
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx512f")) {
        std::fprintf(stderr, "the CPU lacks AVX-512F\n");
        return 1;
    }
    const bool bf16 = __builtin_cpu_supports("avx512bf16"), vnni = __builtin_cpu_supports("avx512vnni");
    bool amx_bf16 = false, amx_int8 = false;
#if defined(IRODORI_HAVE_AMX) && defined(__linux__)
    if (!enable_amx(amx_bf16, amx_int8)) amx_bf16 = amx_int8 = false;
#endif
    // 1 GiB, read 4 times by each thread's share.
    const int64_t n = (int64_t) 1 << 28;
    std::vector<float> memory((size_t) n, 1.0f);
    std::vector<int> counts;
    for (int t = 1; t < most; t *= 2) counts.push_back(t);
    counts.push_back(most);
    for (int threads : counts) {
        const double ops = (double) threads * kIters * kChains * 16;
        const double fma = 2 * ops / on_threads(threads, [](int) { fma_chains(); }) / 1e9;
        const double dp = bf16 ? 4 * ops / on_threads(threads, [](int) { bf16_chains(); }) / 1e9 : 0;
        const double vn = vnni ? 8 * ops / on_threads(threads, [](int) { vnni_chains(); }) / 1e9 : 0;
        double abf = 0, ai8 = 0;
#if defined(IRODORI_HAVE_AMX) && defined(__linux__)
        // Four 16x16 tiles per iteration: 4 * 16 * 16 * 32 * 2 = 65536 BF16 ops, 4 * 16 * 16 * 64 * 2 = 131072 int8 ops.
        const double amx_tiles = (double) threads * kAmxIters * 4;
        if (amx_bf16) abf = amx_tiles * 16384.0 / on_threads(threads, [](int) { amx_bf16_chains(); }) / 1e9;
        if (amx_int8) ai8 = amx_tiles * 32768.0 / on_threads(threads, [](int) { amx_int8_chains(); }) / 1e9;
#endif
        const int64_t share = n / threads;
        const double read = on_threads(threads, [&](int i) {
            float s = 0;
            for (int pass = 0; pass < 4; pass++) {
                // Else the compiler reads once for the four passes, which give the same sum.
                asm volatile("" ::: "memory");
                s += read_sum(memory.data() + i * share, share);
            }
            g_sink = s;
        });
        std::printf("{\"threads\":%d,\"fma_f32_gflops\":%.1f,\"dpbf16_gflops\":%.1f,\"vnni_gops\":%.1f,\"amx_bf16_gflops\":%.1f,\"amx_int8_gops\":%.1f,\"read_gbps\":%.1f}\n",
                    threads, fma, dp, vn, abf, ai8, 4.0 * n * sizeof(float) / read / 1e9);
    }
}
