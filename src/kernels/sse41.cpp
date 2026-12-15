// The x86 kernels with SSE4.1 (and SSE/SSE2/SSE3/SSSE3; no AVX, FMA or F16C), for CPUs without AVX2 such as
// Intel Atom/Celeron/Pentium Silver and x86-64-v2 virtual machines. Matrix products are in sse41-products.cpp.

#include <smmintrin.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "parallel.h"
#include "sse41.h"

namespace irodori {

namespace {

using sse41::abs_ps;
using sse41::hmax_ps;
using sse41::hsum_ps;
using sse41::kChunk;
using sse41::load_ps_tail;
using sse41::rms_scale;
using sse41::store_ps_tail;

// e^x to within a few ulp: 2^n times e^r for r = x - n ln 2 in two parts, by the polynomial of Cephes's expf.
// Inputs below -87.3 flush to +0.0f so subsequent non-FMA mulps in attention cannot produce subnormals.
__m128 exp_ps(__m128 x) {
    const __m128 lo = _mm_set1_ps(-87.3f);
    const __m128 alive = _mm_cmpge_ps(x, lo);
    x = _mm_min_ps(_mm_max_ps(x, lo), _mm_set1_ps(88.0f));
    const __m128 n = _mm_round_ps(_mm_mul_ps(x, _mm_set1_ps(1.44269504088896341f)),
                                  _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m128 r = _mm_sub_ps(x, _mm_mul_ps(n, _mm_set1_ps(0.693359375f)));
    r = _mm_sub_ps(r, _mm_mul_ps(n, _mm_set1_ps(-2.12194440e-4f)));
    __m128 p = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(1.9875691500e-4f), r), _mm_set1_ps(1.3981999507e-3f));
    p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(8.3334519073e-3f));
    p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(4.1665795894e-2f));
    p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(1.6666665459e-1f));
    p = _mm_add_ps(_mm_mul_ps(p, r), _mm_set1_ps(5.0000001201e-1f));
    p = _mm_add_ps(_mm_mul_ps(p, _mm_mul_ps(r, r)), _mm_add_ps(r, _mm_set1_ps(1.0f)));
    const __m128i ni = _mm_cvtps_epi32(n);
    const __m128 pow2n = _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(ni, _mm_set1_epi32(127)), 23));
    return _mm_and_ps(_mm_mul_ps(p, pow2n), alive);
}

__m128 sigmoid_ps(__m128 x) {
    const __m128 one = _mm_set1_ps(1.0f);
    return _mm_div_ps(one, _mm_add_ps(one, exp_ps(_mm_sub_ps(_mm_setzero_ps(), x))));
}

// Accurate to < 2 ulp over all floats: (1 - exp(-2|x|)) / (1 + exp(-2|x|)) for |x| >= 0.5,
// degree-15 odd Taylor polynomial for |x| < 0.5.
__m128 tanh_ps(__m128 x) {
    const __m128 ax = abs_ps(x);
    const __m128 one = _mm_set1_ps(1.0f);
    const __m128 e = exp_ps(_mm_mul_ps(_mm_set1_ps(-2.0f), ax));
    const __m128 hi = _mm_div_ps(_mm_sub_ps(one, e), _mm_add_ps(one, e));
    const __m128 x2 = _mm_mul_ps(ax, ax);
    __m128 p = _mm_add_ps(_mm_mul_ps(x2, _mm_set1_ps(21844.0f / 6081075.0f)), _mm_set1_ps(-1382.0f / 155925.0f));
    p = _mm_add_ps(_mm_mul_ps(p, x2), _mm_set1_ps(62.0f / 2835.0f));
    p = _mm_add_ps(_mm_mul_ps(p, x2), _mm_set1_ps(-17.0f / 315.0f));
    p = _mm_add_ps(_mm_mul_ps(p, x2), _mm_set1_ps(2.0f / 15.0f));
    p = _mm_add_ps(_mm_mul_ps(p, x2), _mm_set1_ps(-1.0f / 3.0f));
    const __m128 lo = _mm_add_ps(_mm_mul_ps(_mm_mul_ps(p, x2), ax), ax);
    const __m128 small = _mm_cmplt_ps(ax, _mm_set1_ps(0.5f));
    const __m128 mag = _mm_blendv_ps(hi, lo, small);
    const __m128 sign = _mm_and_ps(x, _mm_set1_ps(-0.0f));
    const __m128 y = _mm_or_ps(mag, sign);
    return _mm_blendv_ps(y, x, _mm_cmpunord_ps(x, x));
}

template <typename F> void elementwise(int64_t n, F && f) {
    constexpr int64_t chunk = 16 * 1024;
    parallel_for((n + chunk - 1) / chunk, [&](int64_t c) {
        const int64_t end = std::min(n, (c + 1) * chunk);
        for (int64_t i = c * chunk; i < end; i += 4) f(i, end - i);
    });
}

void swiglu(float * a, const float * b, int64_t n) {
    elementwise(n, [&](int64_t i, int64_t rem) {
        const __m128 x = load_ps_tail(a + i, rem);
        store_ps_tail(a + i, rem, _mm_mul_ps(_mm_mul_ps(x, sigmoid_ps(x)), load_ps_tail(b + i, rem)));
    });
}

void sigmoid_gate(float * y, const float * g, int64_t n) {
    elementwise(n, [&](int64_t i, int64_t rem) {
        store_ps_tail(y + i, rem, _mm_mul_ps(load_ps_tail(y + i, rem), sigmoid_ps(load_ps_tail(g + i, rem))));
    });
}

void tanh_op(float * x, int64_t n) {
    elementwise(n, [&](int64_t i, int64_t rem) {
        store_ps_tail(x + i, rem, tanh_ps(load_ps_tail(x + i, rem)));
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
            const __m128 norm = _mm_set1_ps(rms_scale(v, head_dim, eps));
            const bool rot = h < rope_heads;
            for (int64_t d = 0; d < head_dim; d += 4) {
                const int64_t rem = head_dim - d;
                __m128 x = _mm_mul_ps(_mm_mul_ps(load_ps_tail(v + d, rem), norm), load_ps_tail(wh + d, rem));
                if (rot) {
                    const __m128 cs = load_ps_tail(rp + d, rem);
                    const __m128 sc = _mm_shuffle_ps(cs, cs, 0xb1);
                    const __m128 ev = _mm_moveldup_ps(x);
                    const __m128 od = _mm_movehdup_ps(x);
                    x = _mm_addsub_ps(_mm_mul_ps(ev, cs), _mm_mul_ps(od, sc));
                }
                store_ps_tail(v + d, rem, x);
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
            int64_t i = 0;
            for (; i + 4 <= dim; i += 4) {
                _mm_storeu_ps(xr + i, _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(dr + i), _mm_loadu_ps(gate + i)), _mm_loadu_ps(xr + i)));
            }
            if (i < dim) {
                const int64_t rem = dim - i;
                store_ps_tail(xr + i, rem,
                              _mm_add_ps(_mm_mul_ps(load_ps_tail(dr + i, rem), load_ps_tail(gate + i, rem)), load_ps_tail(xr + i, rem)));
            }
        }
    });
}

/**
 * y_r[d0..d0 + 8) = inv_r sum_j s_r[j] v_j[0..8), for nr <= 5 rows at once over a contiguous [n_kv][8] value slice.
 * 5 * 2 = 10 accumulators + 2 value vectors + 1 broadcast + 2 mulps temps = 15/16 XMMs (zero spills).
 */
template <int R>
void weigh_values_8(const float * const * s, int64_t nr, const float * v_slice, int64_t n_kv, int64_t d0,
                    const float * inv, float * const * y) {
    __m128 out0[R], out1[R];
    IRODORI_SSE41_UNROLL for (int r = 0; r < R; r++) out0[r] = out1[r] = _mm_setzero_ps();
    for (int64_t j = 0; j < n_kv; j++) {
        const float * vj = v_slice + j * 8;
        const __m128 v0 = _mm_loadu_ps(vj);
        const __m128 v1 = _mm_loadu_ps(vj + 4);
        IRODORI_SSE41_UNROLL for (int r = 0; r < R; r++) {
            const __m128 p = _mm_set1_ps(s[r][j]);
            out0[r] = _mm_add_ps(out0[r], _mm_mul_ps(p, v0));
            out1[r] = _mm_add_ps(out1[r], _mm_mul_ps(p, v1));
        }
    }
    IRODORI_SSE41_UNROLL for (int r = 0; r < R; r++) {
        if (r >= nr) break;
        const __m128 scale = _mm_set1_ps(inv[r]);
        _mm_storeu_ps(y[r] + d0, _mm_mul_ps(out0[r], scale));
        _mm_storeu_ps(y[r] + d0 + 4, _mm_mul_ps(out1[r], scale));
    }
}

template <bool Scaled>
inline void transpose4x4(const float * src, int64_t src_stride, float * dst, int64_t dst_stride, __m128 scale) {
    __m128 r0 = _mm_loadu_ps(src);
    __m128 r1 = _mm_loadu_ps(src + src_stride);
    __m128 r2 = _mm_loadu_ps(src + 2 * src_stride);
    __m128 r3 = _mm_loadu_ps(src + 3 * src_stride);
    if constexpr (Scaled) {
        r0 = _mm_mul_ps(r0, scale);
        r1 = _mm_mul_ps(r1, scale);
        r2 = _mm_mul_ps(r2, scale);
        r3 = _mm_mul_ps(r3, scale);
    }
    _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
    _mm_storeu_ps(dst, r0);
    _mm_storeu_ps(dst + dst_stride, r1);
    _mm_storeu_ps(dst + 2 * dst_stride, r2);
    _mm_storeu_ps(dst + 3 * dst_stride, r3);
}

void pack_head_kv(const KvSegment * segs, int n_segs, int64_t width, int64_t h, int64_t head_dim, int64_t n_kv,
                  float * kt, float * vh) {
    constexpr int64_t kKeys = 8;
    const int64_t d_blocks = head_dim / 8;
    auto pack_v_row = [&](const float * vj, int64_t dst_j, bool scaled, __m128 sc) {
        for (int64_t b = 0; b < d_blocks; b++) {
            float * vd = vh + (b * n_kv + dst_j) * 8;
            __m128 v0 = _mm_loadu_ps(vj + b * 8);
            __m128 v1 = _mm_loadu_ps(vj + b * 8 + 4);
            if (scaled) {
                v0 = _mm_mul_ps(v0, sc);
                v1 = _mm_mul_ps(v1, sc);
            }
            _mm_storeu_ps(vd, v0);
            _mm_storeu_ps(vd + 4, v1);
        }
    };
    auto pack_scalar = [&](const KvSegment & seg, int64_t j, int64_t dst_j, bool scaled, __m128 sc) {
        const float * kj = seg.k + j * width + h * head_dim;
        const float * vj = seg.v + j * width + h * head_dim;
        float * col = kt + (dst_j / kKeys) * head_dim * kKeys + (dst_j % kKeys);
        if (scaled) {
            for (int64_t d = 0; d < head_dim; d++) col[d * kKeys] = kj[d] * seg.scale;
        } else {
            for (int64_t d = 0; d < head_dim; d++) col[d * kKeys] = kj[d];
        }
        pack_v_row(vj, dst_j, scaled, sc);
    };
    int64_t dst_j = 0;
    for (int s = 0; s < n_segs; s++) {
        const KvSegment & seg = segs[s];
        const bool scaled = seg.scale != 1.0f;
        const __m128 sc = _mm_set1_ps(seg.scale);
        int64_t j = 0;
        const int64_t lead = std::min(seg.len, (4 - (dst_j % 4)) % 4);
        for (; j < lead; j++, dst_j++) pack_scalar(seg, j, dst_j, scaled, sc);
        for (; j + 4 <= seg.len; j += 4, dst_j += 4) {
            const float * kb = seg.k + j * width + h * head_dim;
            float * dst = kt + (dst_j / kKeys) * head_dim * kKeys + (dst_j % kKeys);
            for (int64_t d = 0; d < head_dim; d += 4) {
                if (scaled) {
                    transpose4x4<true>(kb + d, width, dst + d * kKeys, kKeys, sc);
                } else {
                    transpose4x4<false>(kb + d, width, dst + d * kKeys, kKeys, sc);
                }
            }
            for (int64_t i = 0; i < 4; i++) {
                pack_v_row(seg.v + (j + i) * width + h * head_dim, dst_j + i, scaled, sc);
            }
        }
        for (; j < seg.len; j++, dst_j++) pack_scalar(seg, j, dst_j, scaled, sc);
    }
}

void score_and_weigh(const float * q, int64_t r0, int64_t nr, int64_t width, int64_t h, int64_t head_dim, float scale,
                     const float * kt, const float * vh, int64_t n_kv, int64_t padded, float * s, float * y) {
    constexpr int64_t kQ = 5, kKeys = 8;
    alignas(16) float ql[kQ * 128];
    const __m128 sc = _mm_set1_ps(scale);
    for (int64_t rr = 0; rr < kQ; rr++) {
        const float * src = q + (r0 + std::min(rr, nr - 1)) * width + h * head_dim;
        float * dst = ql + rr * head_dim;
        for (int64_t d = 0; d < head_dim; d += 4) _mm_store_ps(dst + d, _mm_mul_ps(_mm_loadu_ps(src + d), sc));
    }
    for (int64_t j = 0; j < padded; j += kKeys) {
        __m128 acc0[kQ], acc1[kQ];
        IRODORI_SSE41_UNROLL for (int rr = 0; rr < kQ; rr++) acc0[rr] = acc1[rr] = _mm_setzero_ps();
        const float * block = kt + j * head_dim;
        for (int64_t d = 0; d < head_dim; d++) {
            const __m128 k0 = _mm_loadu_ps(block + d * kKeys);
            const __m128 k1 = _mm_loadu_ps(block + d * kKeys + 4);
            IRODORI_SSE41_UNROLL for (int rr = 0; rr < kQ; rr++) {
                const __m128 x = _mm_set1_ps(ql[rr * head_dim + d]);
                acc0[rr] = _mm_add_ps(acc0[rr], _mm_mul_ps(x, k0));
                acc1[rr] = _mm_add_ps(acc1[rr], _mm_mul_ps(x, k1));
            }
        }
        IRODORI_SSE41_UNROLL for (int rr = 0; rr < kQ; rr++) {
            float * row = s + rr * padded + j;
            _mm_storeu_ps(row, acc0[rr]);
            _mm_storeu_ps(row + 4, acc1[rr]);
        }
    }
    float inv[kQ];
    for (int64_t rr = 0; rr < nr; rr++) {
        float * sr = s + rr * padded;
        __m128 most0 = _mm_set1_ps(-INFINITY), most1 = most0;
        int64_t j = 0;
        for (; j + 8 <= n_kv; j += 8) {
            most0 = _mm_max_ps(most0, _mm_loadu_ps(sr + j));
            most1 = _mm_max_ps(most1, _mm_loadu_ps(sr + j + 4));
        }
        for (; j + 4 <= n_kv; j += 4) most0 = _mm_max_ps(most0, _mm_loadu_ps(sr + j));
        float m_scalar = hmax_ps(_mm_max_ps(most0, most1));
        for (; j < n_kv; j++) m_scalar = std::max(m_scalar, sr[j]);
        const __m128 m = _mm_set1_ps(m_scalar);
        __m128 sum0 = _mm_setzero_ps(), sum1 = sum0;
        j = 0;
        for (; j + 8 <= n_kv; j += 8) {
            const __m128 e0 = exp_ps(_mm_sub_ps(_mm_loadu_ps(sr + j), m));
            const __m128 e1 = exp_ps(_mm_sub_ps(_mm_loadu_ps(sr + j + 4), m));
            _mm_storeu_ps(sr + j, e0);
            _mm_storeu_ps(sr + j + 4, e1);
            sum0 = _mm_add_ps(sum0, e0);
            sum1 = _mm_add_ps(sum1, e1);
        }
        for (; j + 4 <= n_kv; j += 4) {
            const __m128 e = exp_ps(_mm_sub_ps(_mm_loadu_ps(sr + j), m));
            _mm_storeu_ps(sr + j, e);
            sum0 = _mm_add_ps(sum0, e);
        }
        float total = hsum_ps(_mm_add_ps(sum0, sum1));
        for (; j < n_kv; j++) {
            const float diff = sr[j] - m_scalar;
            const float e = diff >= -87.3f ? std::exp(diff) : 0.0f;
            sr[j] = e;
            total += e;
        }
        inv[rr] = 1.0f / total;
    }
    const float * sr[kQ];
    float * yr[kQ];
    for (int64_t rr = 0; rr < kQ; rr++) {
        const int64_t r = std::min(rr, nr - 1);
        sr[rr] = s + r * padded;
        yr[rr] = y + (r0 + r) * width + h * head_dim;
    }
    const int64_t d_blocks = head_dim / 8;
    for (int64_t b = 0; b < d_blocks; b++) {
        weigh_values_8<kQ>(sr, nr, vh + b * n_kv * 8, n_kv, b * 8, inv, yr);
    }
}

void attention(const float * q, int64_t n_q, const KvSegment * segs, int n_segs, int64_t heads,
               int64_t head_dim, float scale, float * y) {
    if (head_dim <= 0 || head_dim % 16 != 0 || head_dim > 128) throw std::logic_error("heads must be a multiple of 16 values, at most 128");
    int64_t n_kv = 0;
    for (int s = 0; s < n_segs; s++) n_kv += segs[s].len;
    constexpr int64_t kQ = 5, kKeys = 8;
    const int64_t width = heads * head_dim, padded = (n_kv + kKeys - 1) / kKeys * kKeys;
    parallel_for(heads, [&](int64_t h) {
        thread_local std::vector<float> kt, vh, s;
        kt.resize((size_t) (head_dim * padded));
        vh.resize((size_t) (n_kv * head_dim));
        s.resize((size_t) (kQ * padded));
        pack_head_kv(segs, n_segs, width, h, head_dim, n_kv, kt.data(), vh.data());
        for (int64_t r0 = 0; r0 < n_q; r0 += kQ) {
            score_and_weigh(q, r0, std::min(kQ, n_q - r0), width, h, head_dim, scale, kt.data(), vh.data(), n_kv, padded, s.data(), y);
        }
    });
}

}  // namespace

namespace sse41 {

void snake(const float * x, float * y, int64_t t, int64_t c, const float * alpha, const float * inv_alpha) {
    parallel_for((t + kChunk - 1) / kChunk, [&](int64_t chunk) {
        for (int64_t n = chunk * kChunk; n < std::min(t, (chunk + 1) * kChunk); n++) {
            snake_row(x + n * c, y + n * c, c, {alpha, inv_alpha});
        }
    });
}

void rms_norm_modulate(const float * x, int64_t rows, int64_t dim, float eps, const float * shift, const float * scale, float * y) {
    const __m128 one = _mm_set1_ps(1.0f);
    parallel_for((rows + 15) / 16, [&](int64_t c) {
        for (int64_t r = c * 16; r < std::min(rows, c * 16 + 16); r++) {
            const float * xr = x + r * dim;
            float * yr = y + r * dim;
            const __m128 norm = _mm_set1_ps(rms_scale(xr, dim, eps));
            int64_t i = 0;
            for (; i + 4 <= dim; i += 4) {
                const __m128 xv = _mm_loadu_ps(xr + i);
                const __m128 sv = _mm_add_ps(_mm_loadu_ps(scale + i), one);
                const __m128 sh = _mm_loadu_ps(shift + i);
                _mm_storeu_ps(yr + i, _mm_add_ps(_mm_mul_ps(_mm_mul_ps(xv, norm), sv), sh));
            }
            if (i < dim) {
                const int64_t rem = dim - i;
                const __m128 xv = load_ps_tail(xr + i, rem);
                const __m128 sv = _mm_add_ps(load_ps_tail(scale + i, rem), one);
                const __m128 sh = load_ps_tail(shift + i, rem);
                store_ps_tail(yr + i, rem, _mm_add_ps(_mm_mul_ps(_mm_mul_ps(xv, norm), sv), sh));
            }
        }
    });
}

}  // namespace sse41

const Kernels & sse41_kernels() {
    static const Kernels k{"sse41", Precision::F32, sse41::pack, sse41::conv1d, sse41::linear_group,
                           sse41::conv_transpose, sse41::snake, sse41::snake_conv1d, sse41::snake_conv_transpose,
                           sse41::residual_units, attention, swiglu, sigmoid_gate, tanh_op, sse41::rms_norm_modulate,
                           qk_norm_rope, add_gated};
    return k;
}

}  // namespace irodori
