// The x86 kernels with AVX-512F, BW and VL, and BF16 and VNNI for those precisions: the set both of Muse's hosts (Zen 5
// and Cooper Lake) have. The matrix products are in avx512-products.cpp; here the element-wise work and the attention.

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <type_traits>

#include "avx512.h"
#include "parallel.h"

#if defined(__clang__)
#define UNROLL _Pragma("unroll")
#else
#define UNROLL _Pragma("GCC unroll 16")
#endif

namespace irodori {

namespace {

using avx512::lanes;

constexpr int64_t kChunk = 96;

// e^x to within a few ulp: 2^n times e^r for r = x - n ln 2 in two parts, by the polynomial of Cephes's expf.
__m512 exp_ps(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.3f)), _mm512_set1_ps(88.7f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)),
                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 p = _mm512_fmadd_ps(_mm512_set1_ps(1.9875691500e-4f), r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    return _mm512_scalef_ps(p, n);
}

__m512 sigmoid_ps(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.0f);
    return _mm512_div_ps(one, _mm512_add_ps(one, exp_ps(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}

// Accurate to < 2 ulp over all floats: (1 - exp(-2|x|)) / (1 + exp(-2|x|)) for |x| >= 0.5 (no cancellation),
// degree-15 odd Taylor polynomial for |x| < 0.5.
__m512 tanh_ps(__m512 x) {
    const __m512 ax = _mm512_abs_ps(x);
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 e = exp_ps(_mm512_mul_ps(_mm512_set1_ps(-2.0f), ax));
    const __m512 hi = _mm512_div_ps(_mm512_sub_ps(one, e), _mm512_add_ps(one, e));
    const __m512 x2 = _mm512_mul_ps(ax, ax);
    __m512 p = _mm512_fmadd_ps(x2, _mm512_set1_ps(21844.0f / 6081075.0f), _mm512_set1_ps(-1382.0f / 155925.0f));
    p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(62.0f / 2835.0f));
    p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(-17.0f / 315.0f));
    p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(2.0f / 15.0f));
    p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(-1.0f / 3.0f));
    const __m512 lo = _mm512_fmadd_ps(_mm512_mul_ps(p, x2), ax, ax);
    const __mmask16 small = _mm512_cmp_ps_mask(ax, _mm512_set1_ps(0.5f), _CMP_LT_OQ);
    const __m512 mag = _mm512_mask_blend_ps(small, hi, lo);
    const __m512i sign = _mm512_and_si512(_mm512_castps_si512(x), _mm512_set1_epi32((int) 0x80000000u));
    return _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(mag), sign));
}

/** f(i) for the vectors of [0, n), the last masked, cut into chunks for the threads. */
template <typename F> void elementwise(int64_t n, F && f) {
    constexpr int64_t chunk = 16 * 1024;
    parallel_for((n + chunk - 1) / chunk, [&](int64_t c) {
        for (int64_t i = c * chunk; i < std::min(n, (c + 1) * chunk); i += 16) f(i, lanes(n - i));
    });
}

void swiglu(float * a, const float * b, int64_t n) {
    elementwise(n, [&](int64_t i, __mmask16 m) {
        const __m512 x = _mm512_maskz_loadu_ps(m, a + i);
        _mm512_mask_storeu_ps(a + i, m, _mm512_mul_ps(_mm512_mul_ps(x, sigmoid_ps(x)), _mm512_maskz_loadu_ps(m, b + i)));
    });
}

void sigmoid_gate(float * y, const float * g, int64_t n) {
    elementwise(n, [&](int64_t i, __mmask16 m) {
        _mm512_mask_storeu_ps(y + i, m, _mm512_mul_ps(_mm512_maskz_loadu_ps(m, y + i), sigmoid_ps(_mm512_maskz_loadu_ps(m, g + i))));
    });
}

void tanh_op(float * x, int64_t n) {
    elementwise(n, [&](int64_t i, __mmask16 m) {
        _mm512_mask_storeu_ps(x + i, m, tanh_ps(_mm512_maskz_loadu_ps(m, x + i)));
    });
}

/**
 * y_r = inv_r sum_j s_r[j] v_j, v_j being V vectors, for nr <= R rows of scores at once, so that each v_j loaded serves
 * them all and R V sums run side by side; one row at a time waited on each sum's latency.
 */
template <int V, int R>
void weigh_values(const float * const * s, int64_t nr, const float * v, int64_t n_kv, const float * inv, float * const * y) {
    __m512 out[R][V];
    UNROLL for (int r = 0; r < R; r++) {
        UNROLL for (int e = 0; e < V; e++) out[r][e] = _mm512_setzero_ps();
    }
    for (int64_t j = 0; j < n_kv; j++) {
        __m512 vj[V];
        UNROLL for (int e = 0; e < V; e++) vj[e] = _mm512_loadu_ps(v + (j * V + e) * 16);
        UNROLL for (int r = 0; r < R; r++) {
            const __m512 p = _mm512_set1_ps(s[r][j]);
            UNROLL for (int e = 0; e < V; e++) out[r][e] = _mm512_fmadd_ps(p, vj[e], out[r][e]);
        }
    }
    for (int64_t r = 0; r < nr; r++) {
        const __m512 scale = _mm512_set1_ps(inv[r]);
        for (int e = 0; e < V; e++) _mm512_storeu_ps(y[r] + 16 * e, _mm512_mul_ps(out[r][e], scale));
    }
}

// Per head: its keys transposed to [head_dim][keys], so that 16 keys' scores fill a vector, and its values gathered
// to [keys][head_dim]; then 8 queries at a time.
void attention(const float * q, int64_t n_q, const float * k, const float * v, int64_t n_kv, int64_t heads,
               int64_t head_dim, float scale, float * y) {
    if (head_dim % 16 != 0 || head_dim > 128) throw std::logic_error("heads must be a multiple of 16 values, at most 128");
    constexpr int64_t kQ = 8;
    const int64_t width = heads * head_dim, padded = (n_kv + 15) / 16 * 16, vectors = head_dim / 16;
    parallel_for(heads, [&](int64_t h) {
        std::vector<float> kt((size_t) (head_dim * padded), 0.0f), vh((size_t) (n_kv * head_dim)), s((size_t) (kQ * padded));
        for (int64_t j = 0; j < n_kv; j++) {
            const float * kj = k + j * width + h * head_dim;
            for (int64_t d = 0; d < head_dim; d++) kt[(size_t) (d * padded + j)] = kj[d];
            std::copy(v + j * width + h * head_dim, v + j * width + (h + 1) * head_dim, vh.begin() + j * head_dim);
        }
        for (int64_t r0 = 0; r0 < n_q; r0 += kQ) {
            const int64_t nr = std::min(kQ, n_q - r0);
            const float * qr[kQ];
            for (int64_t rr = 0; rr < kQ; rr++) qr[rr] = q + (r0 + std::min(rr, nr - 1)) * width + h * head_dim;
            for (int64_t j = 0; j < padded; j += 16) {
                __m512 acc[kQ];
                UNROLL for (int rr = 0; rr < kQ; rr++) acc[rr] = _mm512_setzero_ps();
                for (int64_t d = 0; d < head_dim; d++) {
                    const __m512 kv = _mm512_loadu_ps(&kt[(size_t) (d * padded + j)]);
                    UNROLL for (int rr = 0; rr < kQ; rr++) acc[rr] = _mm512_fmadd_ps(_mm512_set1_ps(qr[rr][d]), kv, acc[rr]);
                }
                UNROLL for (int rr = 0; rr < kQ; rr++) _mm512_storeu_ps(&s[(size_t) (rr * padded + j)], _mm512_mul_ps(acc[rr], _mm512_set1_ps(scale)));
            }
            float inv[kQ];
            for (int64_t rr = 0; rr < nr; rr++) {
                float * sr = &s[(size_t) (rr * padded)];
                __m512 most = _mm512_set1_ps(-INFINITY);
                for (int64_t j = 0; j < n_kv; j += 16) most = _mm512_max_ps(most, _mm512_mask_loadu_ps(most, lanes(n_kv - j), sr + j));
                const __m512 m = _mm512_set1_ps(_mm512_reduce_max_ps(most));
                __m512 sum = _mm512_setzero_ps();
                for (int64_t j = 0; j < n_kv; j += 16) {
                    const __mmask16 l = lanes(n_kv - j);
                    const __m512 e = _mm512_maskz_mov_ps(l, exp_ps(_mm512_sub_ps(_mm512_loadu_ps(sr + j), m)));
                    _mm512_storeu_ps(sr + j, e);
                    sum = _mm512_add_ps(sum, e);
                }
                inv[rr] = 1.0f / _mm512_reduce_add_ps(sum);
            }
            const int rows = vectors <= 4 ? 4 : 2;
            for (int64_t g = 0; g < nr; g += rows) {
                const int64_t ng = std::min<int64_t>(rows, nr - g);
                const float * sr[4];
                float * yr[4];
                for (int64_t rr = 0; rr < rows; rr++) {
                    const int64_t r = g + std::min(rr, ng - 1);
                    sr[rr] = &s[(size_t) (r * padded)];
                    yr[rr] = y + (r0 + r) * width + h * head_dim;
                }
                switch (vectors) {
                    case 1: weigh_values<1, 4>(sr, ng, vh.data(), n_kv, inv + g, yr); break;
                    case 2: weigh_values<2, 4>(sr, ng, vh.data(), n_kv, inv + g, yr); break;
                    case 3: weigh_values<3, 4>(sr, ng, vh.data(), n_kv, inv + g, yr); break;
                    case 4: weigh_values<4, 4>(sr, ng, vh.data(), n_kv, inv + g, yr); break;
                    case 5: weigh_values<5, 2>(sr, ng, vh.data(), n_kv, inv + g, yr); break;
                    case 6: weigh_values<6, 2>(sr, ng, vh.data(), n_kv, inv + g, yr); break;
                    case 7: weigh_values<7, 2>(sr, ng, vh.data(), n_kv, inv + g, yr); break;
                    default: weigh_values<8, 2>(sr, ng, vh.data(), n_kv, inv + g, yr); break;
                }
            }
        }
    });
}

}  // namespace

namespace avx512 {

void snake(const float * x, float * y, int64_t t, int64_t c, const float * alpha, const float * inv_alpha) {
    parallel_for((t + kChunk - 1) / kChunk, [&](int64_t chunk) {
        for (int64_t n = chunk * kChunk; n < std::min(t, (chunk + 1) * kChunk); n++) {
            snake_row(x + n * c, y + n * c, c, {alpha, inv_alpha});
        }
    });
}

}  // namespace avx512

const Kernels & avx512_kernels() {
    static const Kernels k{"avx512", Precision::F32, avx512::pack, avx512::conv1d, avx512::conv_transpose, avx512::snake,
                           avx512::snake_conv1d, avx512::snake_conv_transpose, avx512::residual_units, attention, swiglu, sigmoid_gate, tanh_op};
    return k;
}

}  // namespace irodori
