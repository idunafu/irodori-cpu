#include <cstdlib>
#include <stdexcept>
#include <thread>

#if defined(IRODORI_HAVE_AMX) && defined(__x86_64__) && defined(__linux__)
#include <cpuid.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "kernels.h"

namespace irodori {

#if defined(__x86_64__)
const Kernels & avx512_kernels();
#if defined(IRODORI_HAVE_AMX) && defined(__linux__)
const Kernels & amx_kernels();
#endif
#endif

namespace {

#if defined(IRODORI_HAVE_AMX) && defined(__x86_64__) && defined(__linux__)
bool cpu_has_amx(Precision p) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    __cpuid(0, eax, ebx, ecx, edx);
    if (eax < 7) return false;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    if ((edx & (1u << 24)) == 0) return false;  // AMX-TILE
    if (p == Precision::BF16) return (edx & (1u << 22)) != 0;  // AMX-BF16
    if (p == Precision::Int8) return (edx & (1u << 25)) != 0;  // AMX-INT8
    return false;
}

bool enable_amx() {
    static const bool ok = [] {
        constexpr long kArchReqXcompPerm = 0x1023;
        constexpr long kXfeatureXtiledata = 18;
        return syscall(SYS_arch_prctl, kArchReqXcompPerm, kXfeatureXtiledata) == 0;
    }();
    return ok;
}
#endif

}  // namespace

const char * precision_name(Precision p) {
    switch (p) {
        case Precision::F32: return "f32";
        case Precision::BF16: return "bf16";
        case Precision::Int8: return "int8";
    }
    return "?";
}

Precision parse_precision(const std::string & name) {
    if (name == "f32") return Precision::F32;
    if (name == "bf16") return Precision::BF16;
    if (name == "int8") return Precision::Int8;
    throw std::runtime_error("the precisions are f32, bf16 and int8, not " + name);
}

Format format_for(Precision p, DType type, const std::string & name) {
    if (type != DType::F32 && type != DType::F16 && type != DType::Q8_0) throw std::runtime_error(name + " is neither F32, F16 nor Q8_0");
    switch (p) {
        // A Q8_0 weight's values d q, rounded to half precision: 11 bits of the 18 their product may take.
        case Precision::F32: return type == DType::F32 ? Format::F32 : Format::F16;
        case Precision::BF16: return Format::BF16;
        case Precision::Int8: return Format::Int8;
    }
    return Format::F32;
}

Kernels select_kernels(Precision p, const char ** why) {
    Kernels k = plain_kernels();
#if defined(__x86_64__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl")) {
        if (p == Precision::BF16 && !__builtin_cpu_supports("avx512bf16")) {
            throw std::runtime_error("--precision bf16 runs on AVX512_BF16, which this CPU lacks; run f32 or int8");
        }
        if (p == Precision::Int8 && !__builtin_cpu_supports("avx512vnni")) {
            throw std::runtime_error("--precision int8 runs on AVX512_VNNI, which this CPU lacks; run f32 or bf16");
        }
#if defined(IRODORI_HAVE_AMX) && defined(__linux__)
        if ((p == Precision::BF16 || p == Precision::Int8) && cpu_has_amx(p)) {
            if (enable_amx()) {
                if (why) *why = p == Precision::BF16 ? "the CPU has AVX-512F, BW, VL, BF16 and AMX-BF16"
                                                     : "the CPU has AVX-512F, BW, VL, VNNI and AMX-INT8";
                k = amx_kernels();
                k.precision = p;
                return k;
            }
            if (why) *why = p == Precision::BF16 ? "the CPU has AVX-512F, BW, VL and BF16 (AMX was not permitted by the OS)"
                                                 : "the CPU has AVX-512F, BW, VL and VNNI (AMX was not permitted by the OS)";
            k = avx512_kernels();
            k.precision = p;
            return k;
        }
#endif
        if (why) *why = p == Precision::F32 ? "the CPU has AVX-512F, BW and VL"
                        : p == Precision::BF16 ? "the CPU has AVX-512F, BW, VL and BF16"
                                               : "the CPU has AVX-512F, BW, VL and VNNI";
        k = avx512_kernels();
    } else if (why) {
        *why = "the CPU lacks AVX-512F, BW or VL, so the plain kernels run, far slower";
    }
#else
    if (why) *why = "no kernels for this ISA yet, so the plain kernels run, far slower";
#endif
    k.precision = p;
    return k;
}

Kernels kernels_from_env(const char ** why) {
    const char * forced = std::getenv("IRODORI_KERNELS");
    const char * precision = std::getenv("IRODORI_PRECISION");
    const Precision p = precision ? parse_precision(precision) : Precision::F32;
    if (forced && std::string(forced) == "plain") {
        if (why) *why = "IRODORI_KERNELS=plain";
        Kernels k = plain_kernels();
        k.precision = p;
        return k;
    }
    return select_kernels(p, why);
}

namespace {

int g_threads = 0;

}  // namespace

void set_threads(int n) { g_threads = n; }

int threads() {
    if (g_threads > 0) return g_threads;
    const unsigned n = std::thread::hardware_concurrency();
    return n > 0 ? (int) n : 1;
}

}  // namespace irodori
