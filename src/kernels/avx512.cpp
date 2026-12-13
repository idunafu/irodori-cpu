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

inline float rms_scale(const float * x, int64_t n, float eps) {
    __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512d a = _mm512_cvtps_pd(_mm256_loadu_ps(x + i));
        const __m512d b = _mm512_cvtps_pd(_mm256_loadu_ps(x + i + 8));
        s0 = _mm512_fmadd_pd(a, a, s0);
        s1 = _mm512_fmadd_pd(b, b, s1);
    }
    double sum = _mm512_reduce_add_pd(_mm512_add_pd(s0, s1));
    for (; i < n; i++) sum += (double) x[i] * x[i];
    return 1.0f / std::sqrt((float) (sum / (double) n) + eps);
}

void rms_norm_modulate(const float * x, int64_t rows, int64_t dim, float eps, const float * shift, const float * scale, float * y) {
    const __m512 one = _mm512_set1_ps(1.0f);
    parallel_for((rows + 15) / 16, [&](int64_t c) {
        for (int64_t r = c * 16; r < std::min(rows, c * 16 + 16); r++) {
            const float * xr = x + r * dim;
            float * yr = y + r * dim;
            const __m512 norm = _mm512_set1_ps(rms_scale(xr, dim, eps));
            for (int64_t i = 0; i < dim; i += 16) {
                const __mmask16 m = lanes(dim - i);
                const __m512 xv = _mm512_maskz_loadu_ps(m, xr + i);
                const __m512 sv = _mm512_add_ps(_mm512_maskz_loadu_ps(m, scale + i), one);
                const __m512 sh = _mm512_maskz_loadu_ps(m, shift + i);
                _mm512_mask_storeu_ps(yr + i, m, _mm512_fmadd_ps(_mm512_mul_ps(xv, norm), sv, sh));
            }
        }
    });
}

void qk_norm_rope(float * q, float * k, int64_t rows, int64_t frames, int64_t heads, int64_t rope_heads,
                  int64_t head_dim, float eps, const float * q_weight, const float * k_weight, const float * rope) {
    if (head_dim % 2 != 0) throw std::logic_error("qk_norm_rope requires an even head_dim");
    const int64_t dim = heads * head_dim;
    auto apply = [&](float * a, int64_t f, const float * w) {
        const float * rp = rope + f * head_dim;
        for (int64_t h = 0; h < heads; h++) {
            float * v = a + h * head_dim;
            const float * wh = w + h * head_dim;
            const __m512 norm = _mm512_set1_ps(rms_scale(v, head_dim, eps));
            const bool rot = h < rope_heads;
            for (int64_t d = 0; d < head_dim; d += 16) {
                const __mmask16 m = lanes(head_dim - d);
                __m512 x = _mm512_mul_ps(_mm512_mul_ps(_mm512_maskz_loadu_ps(m, v + d), norm), _mm512_maskz_loadu_ps(m, wh + d));
                if (rot) {
                    const __m512 cs = _mm512_maskz_loadu_ps(m, rp + d);
                    const __m512 sc = _mm512_permute_ps(cs, 0xb1);
                    const __m512 ev = _mm512_moveldup_ps(x);
                    const __m512 od = _mm512_movehdup_ps(x);
                    x = _mm512_fmaddsub_ps(ev, cs, _mm512_mul_ps(od, sc));
                }
                _mm512_mask_storeu_ps(v + d, m, x);
            }
        }
    };
    parallel_for((rows + 15) / 16, [&](int64_t c) {
        for (int64_t r = c * 16; r < std::min(rows, c * 16 + 16); r++) {
            const int64_t f = r % frames;
            apply(q + r * dim, f, q_weight);
            if (k) apply(k + r * dim, f, k_weight);
        }
    });
}

void add_gated(float * x, const float * d, const float * gate, int64_t rows, int64_t dim) {
    parallel_for((rows + 15) / 16, [&](int64_t c) {
        for (int64_t r = c * 16; r < std::min(rows, c * 16 + 16); r++) {
            float * xr = x + r * dim;
            const float * dr = d + r * dim;
            for (int64_t i = 0; i < dim; i += 16) {
                const __mmask16 m = lanes(dim - i);
                const __m512 xv = _mm512_maskz_loadu_ps(m, xr + i);
                const __m512 dv = _mm512_maskz_loadu_ps(m, dr + i);
                const __m512 gv = _mm512_maskz_loadu_ps(m, gate + i);
                _mm512_mask_storeu_ps(xr + i, m, _mm512_fmadd_ps(dv, gv, xv));
            }
        }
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

// Each head's keys are transposed in blocks of 32. A query broadcast feeds two vectors of scores and 12 queries
// share each pair of key vectors. The 24 accumulators fit beside the operands, as in the F32 products.
void attention(const float * q, int64_t n_q, const float * k, const float * v, int64_t n_kv, int64_t heads,
               int64_t head_dim, float scale, float * y) {
    if (head_dim <= 0 || head_dim % 16 != 0 || head_dim > 128) throw std::logic_error("heads must be a multiple of 16 values, at most 128");
    constexpr int64_t kQ = 12, kKeys = 32;
    const int64_t width = heads * head_dim, padded = (n_kv + kKeys - 1) / kKeys * kKeys, vectors = head_dim / 16;
    parallel_for(heads, [&](int64_t h) {
        // The softmax masks the unused keys of the last block before either reduction.
        thread_local std::vector<float> kt, vh, s;
        kt.resize((size_t) (head_dim * padded));
        vh.resize((size_t) (n_kv * head_dim));
        s.resize((size_t) (kQ * padded));
        for (int64_t j = 0; j < n_kv; j++) {
            const float * kj = k + j * width + h * head_dim;
            float * col = kt.data() + j / kKeys * head_dim * kKeys + j % kKeys;
            for (int64_t d = 0; d < head_dim; d++) col[d * kKeys] = kj[d];
            std::copy(v + j * width + h * head_dim, v + j * width + (h + 1) * head_dim, vh.begin() + j * head_dim);
        }
        for (int64_t r0 = 0; r0 < n_q; r0 += kQ) {
            const int64_t nr = std::min(kQ, n_q - r0);
            const float * qr[kQ];
            for (int64_t rr = 0; rr < kQ; rr++) qr[rr] = q + (r0 + std::min(rr, nr - 1)) * width + h * head_dim;
            for (int64_t j = 0; j < padded; j += kKeys) {
                __m512 acc0[kQ], acc1[kQ];
                UNROLL for (int rr = 0; rr < kQ; rr++) acc0[rr] = acc1[rr] = _mm512_setzero_ps();
                const float * block = kt.data() + j * head_dim;
                for (int64_t d = 0; d < head_dim; d++) {
                    const __m512 k0 = _mm512_loadu_ps(block + d * kKeys);
                    const __m512 k1 = _mm512_loadu_ps(block + d * kKeys + 16);
                    UNROLL for (int rr = 0; rr < kQ; rr++) {
                        const __m512 x = _mm512_set1_ps(qr[rr][d]);
                        acc0[rr] = _mm512_fmadd_ps(x, k0, acc0[rr]);
                        acc1[rr] = _mm512_fmadd_ps(x, k1, acc1[rr]);
                    }
                }
                UNROLL for (int rr = 0; rr < kQ; rr++) {
                    float * row = s.data() + rr * padded + j;
                    _mm512_storeu_ps(row, _mm512_mul_ps(acc0[rr], _mm512_set1_ps(scale)));
                    _mm512_storeu_ps(row + 16, _mm512_mul_ps(acc1[rr], _mm512_set1_ps(scale)));
                }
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
            const int rows = vectors <= 4 ? 6 : 2;
            for (int64_t g = 0; g < nr; g += rows) {
                const int64_t ng = std::min<int64_t>(rows, nr - g);
                const float * sr[6];
                float * yr[6];
                for (int64_t rr = 0; rr < rows; rr++) {
                    const int64_t r = g + std::min(rr, ng - 1);
                    sr[rr] = &s[(size_t) (r * padded)];
                    yr[rr] = y + (r0 + r) * width + h * head_dim;
                }
                switch (vectors) {
                    case 1: weigh_values<1, 6>(sr, ng, vh.data(), n_kv, inv + g, yr); break;
                    case 2: weigh_values<2, 6>(sr, ng, vh.data(), n_kv, inv + g, yr); break;
                    case 3: weigh_values<3, 6>(sr, ng, vh.data(), n_kv, inv + g, yr); break;
                    case 4: weigh_values<4, 6>(sr, ng, vh.data(), n_kv, inv + g, yr); break;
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
    static const Kernels k{"avx512", Precision::F32, avx512::pack, avx512::conv1d, avx512::linear_group,
                           avx512::conv_transpose, avx512::snake, avx512::snake_conv1d, avx512::snake_conv_transpose,
                           avx512::residual_units, attention, swiglu, sigmoid_gate, rms_norm_modulate, qk_norm_rope,
                           add_gated};
    return k;
}

}  // namespace irodori
