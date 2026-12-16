// The AVX-VNNI int8 matrix product tiles (VEX-encoded 256-bit vpdpbusd). Built only with -mavx2 -mfma -mf16c -mavxvnni
// so the pure AVX2 translation units never emit AVX-VNNI instructions.

#include "int8.h"

namespace irodori::avx2 {

namespace {

// Use the intrinsic on every compiler so GCC keeps all 10 accumulators in YMM registers (5x16 tiles).
struct Vnni {
    static constexpr int rows = kRows8;
    static constexpr bool offset = true;
    static __m256i add(__m256i acc, __m256i a, __m256i b) { return _mm256_dpbusd_avx_epi32(acc, a, b); }
};

}  // namespace

void run_avx2_vnni(const Product & p, int64_t r_begin, int64_t r_end, int64_t t_begin, int64_t t_end, const void * zeros,
                   const float * zero_scale) {
    if (p.w->out == 1 && p.y_stride == 1) return out1_int8<Vnni>(p, r_begin, r_end, zeros, zero_scale);
    for (int64_t t = t_begin; t < t_end; t++) run_int8_tile<Vnni>(p, r_begin, r_end, t, zeros, zero_scale);
}

}  // namespace irodori::avx2
