// Element-wise work, float32 attention and pure-AVX2 int8 for the AVX2 family.
// Both avx2 and avx2-vnni share everything except the int8 dot product (here vs vnni.cpp).

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "attention-bf16.h"
#include "int8.h"
#include "parallel.h"

namespace irodori {

namespace avx2 {

void run_avx2_int8(const Product & p, int64_t r_begin, int64_t r_end, int64_t t_begin, int64_t t_end, const void * zeros,
                   const float * zero_scale) {
    if (p.w->out == 1 && p.y_stride == 1) return out1_int8_pure(p, r_begin, r_end, zeros, zero_scale);
    for (int64_t t = t_begin; t < t_end; t++) {
        const int64_t cols = std::min<int64_t>(kCols8, p.w->out - t * kCols8);
        if (p.n_terms <= 0 || r_begin >= r_end) continue;
        const int64_t step = p.n_terms > 1 ? kChunk : (r_end - r_begin);
        for (int64_t rb = r_begin; rb < r_end; rb += step) {
            const int64_t re = std::min(r_end, rb + step);
            if (cols > 8) {
                tap_int8_cols_pure<2, true>(p, 0, rb, re, t, cols, zeros, zero_scale);
                for (int j = 1; j < p.n_terms; j++) tap_int8_cols_pure<2, false>(p, j, rb, re, t, cols, zeros, zero_scale);
            } else {
                tap_int8_cols_pure<1, true>(p, 0, rb, re, t, cols, zeros, zero_scale);
                for (int j = 1; j < p.n_terms; j++) tap_int8_cols_pure<1, false>(p, j, rb, re, t, cols, zeros, zero_scale);
            }
        }
    }
}

void snake(const float * x, float * y, int64_t t, int64_t c, const float * alpha, const float * inv_alpha) {
    parallel_for((t + kChunk - 1) / kChunk, [&](int64_t chunk) {
        for (int64_t n = chunk * kChunk; n < std::min(t, (chunk + 1) * kChunk); n++) {
            snake_row(x + n * c, y + n * c, c, {alpha, inv_alpha});
        }
    });
}

void rms_norm_modulate(const float * x, int64_t rows, int64_t dim, float eps, const float * shift, const float * scale,
                       float * y) {
    const __m256 one = _mm256_set1_ps(1.0f);
    parallel_for((rows + 15) / 16, [&](int64_t c) {
        for (int64_t r = c * 16; r < std::min(rows, c * 16 + 16); r++) {
            const float * xr = x + r * dim;
            float * yr = y + r * dim;
            const __m256 norm = _mm256_set1_ps(rms_scale(xr, dim, eps));
            int64_t i = 0;
            for (; i + 8 <= dim; i += 8) {
                const __m256 xv = _mm256_loadu_ps(xr + i);
                const __m256 sv = _mm256_add_ps(_mm256_loadu_ps(scale + i), one);
                const __m256 sh = _mm256_loadu_ps(shift + i);
                _mm256_storeu_ps(yr + i, _mm256_fmadd_ps(_mm256_mul_ps(xv, norm), sv, sh));
            }
            if (i < dim) {
                const int64_t rem = dim - i;
                const __m256 xv = load_ps_tail(xr + i, rem);
                const __m256 sv = _mm256_add_ps(load_ps_tail(scale + i, rem), one);
                const __m256 sh = load_ps_tail(shift + i, rem);
                store_ps_tail(yr + i, rem, _mm256_fmadd_ps(_mm256_mul_ps(xv, norm), sv, sh));
            }
        }
    });
}

}  // namespace avx2

namespace {

using avx2::abs_ps;
using avx2::exp_ps;
using avx2::hmax_ps;
using avx2::hsum_ps;
using avx2::load_ps_tail;
using avx2::rms_scale;
using avx2::store_ps_tail;
using avx2::transpose8x8;

__m256 sigmoid_ps(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    return _mm256_div_ps(one, _mm256_add_ps(one, exp_ps(_mm256_sub_ps(_mm256_setzero_ps(), x))));
}

// (1 - exp(-2|x|)) / (1 + exp(-2|x|)) for |x| >= 0.5, degree-15 odd Taylor polynomial below it; NaN stays NaN.
__m256 tanh_ps(__m256 x) {
    const __m256 ax = abs_ps(x);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 e = exp_ps(_mm256_mul_ps(_mm256_set1_ps(-2.0f), ax));
    const __m256 hi = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
    const __m256 x2 = _mm256_mul_ps(ax, ax);
    __m256 p = _mm256_fmadd_ps(x2, _mm256_set1_ps(21844.0f / 6081075.0f), _mm256_set1_ps(-1382.0f / 155925.0f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(62.0f / 2835.0f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(-17.0f / 315.0f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(2.0f / 15.0f));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(-1.0f / 3.0f));
    const __m256 lo = _mm256_fmadd_ps(_mm256_mul_ps(p, x2), ax, ax);
    const __m256 small = _mm256_cmp_ps(ax, _mm256_set1_ps(0.5f), _CMP_LT_OQ);
    const __m256 mag = _mm256_blendv_ps(hi, lo, small);
    const __m256 sign = _mm256_and_ps(x, _mm256_set1_ps(-0.0f));
    const __m256 y = _mm256_or_ps(mag, sign);
    return _mm256_blendv_ps(y, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
}

template <typename F> void elementwise(int64_t n, F && f) {
    constexpr int64_t chunk = 16 * 1024;
    parallel_for((n + chunk - 1) / chunk, [&](int64_t c) {
        const int64_t end = std::min(n, (c + 1) * chunk);
        for (int64_t i = c * chunk; i < end; i += 8) f(i, end - i);
    });
}

void swiglu(float * a, const float * b, int64_t n) {
    elementwise(n, [&](int64_t i, int64_t rem) {
        const __m256 x = load_ps_tail(a + i, rem);
        store_ps_tail(a + i, rem, _mm256_mul_ps(_mm256_mul_ps(x, sigmoid_ps(x)), load_ps_tail(b + i, rem)));
    });
}

void sigmoid_gate(float * y, const float * g, int64_t n) {
    elementwise(n, [&](int64_t i, int64_t rem) {
        store_ps_tail(y + i, rem, _mm256_mul_ps(load_ps_tail(y + i, rem), sigmoid_ps(load_ps_tail(g + i, rem))));
    });
}

void tanh_op(float * x, int64_t n) {
    elementwise(n, [&](int64_t i, int64_t rem) { store_ps_tail(x + i, rem, tanh_ps(load_ps_tail(x + i, rem))); });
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
            const __m256 norm = _mm256_set1_ps(rms_scale(v, head_dim, eps));
            const bool rot = h < rope_heads;
            for (int64_t d = 0; d < head_dim; d += 8) {
                const int64_t rem = head_dim - d;
                __m256 x = _mm256_mul_ps(_mm256_mul_ps(load_ps_tail(v + d, rem), norm), load_ps_tail(wh + d, rem));
                if (rot) {
                    const __m256 cs = load_ps_tail(rp + d, rem);
                    const __m256 sc = _mm256_permute_ps(cs, 0xb1);
                    const __m256 ev = _mm256_moveldup_ps(x);
                    const __m256 od = _mm256_movehdup_ps(x);
                    x = _mm256_fmaddsub_ps(ev, cs, _mm256_mul_ps(od, sc));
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
            for (; i + 8 <= dim; i += 8) {
                _mm256_storeu_ps(xr + i, _mm256_fmadd_ps(_mm256_loadu_ps(dr + i), _mm256_loadu_ps(gate + i), _mm256_loadu_ps(xr + i)));
            }
            if (i < dim) {
                const int64_t rem = dim - i;
                store_ps_tail(xr + i, rem,
                              _mm256_fmadd_ps(load_ps_tail(dr + i, rem), load_ps_tail(gate + i, rem), load_ps_tail(xr + i, rem)));
            }
        }
    });
}

// 6 queries x 16 head_dim outputs = 12 YMM accumulators + 2 V loads + 1 broadcast score = 15/16 YMMs.
template <int R>
void weigh_values_16(const float * const * s, int64_t nr, const float * v_block, int64_t n_kv, int64_t d_off,
                     const float * inv, float * const * y) {
    __m256 out0[R], out1[R];
    IRODORI_AVX2_UNROLL for (int r = 0; r < R; r++) out0[r] = out1[r] = _mm256_setzero_ps();
    for (int64_t j = 0; j < n_kv; j++) {
        const __m256 v0 = _mm256_loadu_ps(v_block + j * 16);
        const __m256 v1 = _mm256_loadu_ps(v_block + j * 16 + 8);
        IRODORI_AVX2_UNROLL for (int r = 0; r < R; r++) {
            const __m256 p = _mm256_broadcast_ss(s[r] + j);
            out0[r] = _mm256_fmadd_ps(p, v0, out0[r]);
            out1[r] = _mm256_fmadd_ps(p, v1, out1[r]);
        }
    }
    IRODORI_AVX2_UNROLL for (int r = 0; r < R; r++) {
        if (r >= nr) break;
        const __m256 scale = _mm256_set1_ps(inv[r]);
        _mm256_storeu_ps(y[r] + d_off, _mm256_mul_ps(out0[r], scale));
        _mm256_storeu_ps(y[r] + d_off + 8, _mm256_mul_ps(out1[r], scale));
    }
}

void pack_head_kv(const KvSegment * segs, int n_segs, int64_t width, int64_t h, int64_t head_dim, int64_t n_kv, float * kt,
                  float * vh) {
    constexpr int64_t kKeys = 16;
    const int64_t d_blocks = head_dim / 16;
    auto pack_v = [&](const float * vj, int64_t dst_j, bool scaled, __m256 sc) {
        for (int64_t b = 0; b < d_blocks; b++) {
            float * vd = vh + (b * n_kv + dst_j) * 16;
            __m256 v0 = _mm256_loadu_ps(vj + b * 16);
            __m256 v1 = _mm256_loadu_ps(vj + b * 16 + 8);
            if (scaled) {
                v0 = _mm256_mul_ps(v0, sc);
                v1 = _mm256_mul_ps(v1, sc);
            }
            _mm256_storeu_ps(vd, v0);
            _mm256_storeu_ps(vd + 8, v1);
        }
    };
    auto pack_scalar = [&](const KvSegment & seg, int64_t j, int64_t dst_j, bool scaled, __m256 sc) {
        const float * kj = seg.k + j * width + h * head_dim;
        const float * vj = seg.v + j * width + h * head_dim;
        float * col = kt + (dst_j / kKeys) * head_dim * kKeys + (dst_j % kKeys);
        if (scaled) {
            for (int64_t d = 0; d < head_dim; d++) col[d * kKeys] = kj[d] * seg.scale;
        } else {
            for (int64_t d = 0; d < head_dim; d++) col[d * kKeys] = kj[d];
        }
        pack_v(vj, dst_j, scaled, sc);
    };
    int64_t dst_j = 0;
    for (int s = 0; s < n_segs; s++) {
        const KvSegment & seg = segs[s];
        const bool scaled = seg.scale != 1.0f;
        const __m256 sc = _mm256_set1_ps(seg.scale);
        int64_t j = 0;
        const int64_t lead = std::min(seg.len, (8 - (dst_j % 8)) % 8);
        for (; j < lead; j++, dst_j++) pack_scalar(seg, j, dst_j, scaled, sc);
        for (; j + 8 <= seg.len; j += 8, dst_j += 8) {
            const float * kb = seg.k + j * width + h * head_dim;
            float * dst = kt + (dst_j / kKeys) * head_dim * kKeys + (dst_j % kKeys);
            for (int64_t d = 0; d < head_dim; d += 8) {
                if (scaled) {
                    transpose8x8<true>(kb + d, width, dst + d * kKeys, kKeys, sc);
                } else {
                    transpose8x8<false>(kb + d, width, dst + d * kKeys, kKeys, sc);
                }
            }
            for (int64_t i = 0; i < 8; i++) pack_v(seg.v + (j + i) * width + h * head_dim, dst_j + i, scaled, sc);
        }
        for (; j < seg.len; j++, dst_j++) pack_scalar(seg, j, dst_j, scaled, sc);
    }
}

void score_and_weigh(const float * q, int64_t r0, int64_t nr, int64_t width, int64_t h, int64_t head_dim, float scale,
                     const float * kt, const float * vh, int64_t n_kv, int64_t padded, float * s, float * y) {
    constexpr int64_t kQ = 6, kKeys = 16;
    alignas(32) float ql[kQ * 128];
    const __m256 sc = _mm256_set1_ps(scale);
    for (int64_t rr = 0; rr < kQ; rr++) {
        const float * src = q + (r0 + std::min(rr, nr - 1)) * width + h * head_dim;
        float * dst = ql + rr * head_dim;
        for (int64_t d = 0; d < head_dim; d += 8) _mm256_store_ps(dst + d, _mm256_mul_ps(_mm256_loadu_ps(src + d), sc));
    }
    for (int64_t j = 0; j < padded; j += kKeys) {
        __m256 acc0[kQ], acc1[kQ];
        IRODORI_AVX2_UNROLL for (int rr = 0; rr < kQ; rr++) acc0[rr] = acc1[rr] = _mm256_setzero_ps();
        const float * block = kt + j * head_dim;
        for (int64_t d = 0; d < head_dim; d++) {
            const __m256 k0 = _mm256_loadu_ps(block + d * kKeys);
            const __m256 k1 = _mm256_loadu_ps(block + d * kKeys + 8);
            IRODORI_AVX2_UNROLL for (int rr = 0; rr < kQ; rr++) {
                const __m256 x = _mm256_broadcast_ss(ql + rr * head_dim + d);
                acc0[rr] = _mm256_fmadd_ps(x, k0, acc0[rr]);
                acc1[rr] = _mm256_fmadd_ps(x, k1, acc1[rr]);
            }
        }
        IRODORI_AVX2_UNROLL for (int rr = 0; rr < kQ; rr++) {
            float * row = s + rr * padded + j;
            _mm256_storeu_ps(row, acc0[rr]);
            _mm256_storeu_ps(row + 8, acc1[rr]);
        }
    }
    float inv[kQ];
    for (int64_t rr = 0; rr < nr; rr++) {
        float * sr = s + rr * padded;
        __m256 most = _mm256_set1_ps(-INFINITY);
        int64_t j = 0;
        for (; j + 8 <= n_kv; j += 8) most = _mm256_max_ps(most, _mm256_loadu_ps(sr + j));
        float m_scalar = hmax_ps(most);
        for (; j < n_kv; j++) m_scalar = std::max(m_scalar, sr[j]);
        const __m256 m = _mm256_set1_ps(m_scalar);
        __m256 sum0 = _mm256_setzero_ps(), sum1 = _mm256_setzero_ps();
        j = 0;
        for (; j + 16 <= n_kv; j += 16) {
            const __m256 e0 = exp_ps(_mm256_sub_ps(_mm256_loadu_ps(sr + j), m));
            const __m256 e1 = exp_ps(_mm256_sub_ps(_mm256_loadu_ps(sr + j + 8), m));
            _mm256_storeu_ps(sr + j, e0);
            _mm256_storeu_ps(sr + j + 8, e1);
            sum0 = _mm256_add_ps(sum0, e0);
            sum1 = _mm256_add_ps(sum1, e1);
        }
        for (; j + 8 <= n_kv; j += 8) {
            const __m256 e = exp_ps(_mm256_sub_ps(_mm256_loadu_ps(sr + j), m));
            _mm256_storeu_ps(sr + j, e);
            sum0 = _mm256_add_ps(sum0, e);
        }
        float total = hsum_ps(_mm256_add_ps(sum0, sum1));
        for (; j < n_kv; j++) {
            const float e = std::exp(sr[j] - m_scalar);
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
    const int64_t d_blocks = head_dim / 16;
    for (int64_t b = 0; b < d_blocks; b++) {
        weigh_values_16<kQ>(sr, nr, vh + b * n_kv * 16, n_kv, b * 16, inv, yr);
    }
}

thread_local std::vector<float> t_attn_kt, t_attn_vh, t_attn_s;

void attention(const float * q, int64_t n_q, const KvSegment * segs, int n_segs, int64_t heads, int64_t head_dim,
               float scale, float * y) {
    if (head_dim <= 0 || head_dim % 16 != 0 || head_dim > 128) {
        throw std::logic_error("heads must be a multiple of 16 values, at most 128");
    }
    int64_t n_kv = 0;
    for (int s = 0; s < n_segs; s++) n_kv += segs[s].len;
    constexpr int64_t kQ = 6, kKeys = 16;
    const int64_t width = heads * head_dim, padded = (n_kv + kKeys - 1) / kKeys * kKeys;
    parallel_for(heads, [&](int64_t h) {
        auto & kt = t_attn_kt, & vh = t_attn_vh, & s = t_attn_s;
        kt.resize((size_t) (head_dim * padded));
        vh.resize((size_t) (n_kv * head_dim));
        s.resize((size_t) (kQ * padded));
        pack_head_kv(segs, n_segs, width, h, head_dim, n_kv, kt.data(), vh.data());
        for (int64_t r0 = 0; r0 < n_q; r0 += kQ) {
            score_and_weigh(q, r0, std::min(kQ, n_q - r0), width, h, head_dim, scale, kt.data(), vh.data(), n_kv, padded, s.data(), y);
        }
    });
}

void release_scratch() {
    std::vector<float>().swap(t_attn_kt);
    std::vector<float>().swap(t_attn_vh);
    std::vector<float>().swap(t_attn_s);
    avx2::release_bf16_attention();
    avx2::release_products_scratch();
    avx2::release_codec_scratch();
    avx2::release_spectral_scratch();
    avx2::release_pack_scratch();
}

using namespace avx2;

template <const Products & P, auto Method, class Result, class... Args> Result bind(Args... args) {
    return (P.*Method)(args...);
}

template <const Products & P> Kernels family(const char * name) {
    auto pack_fn = P.vnni ?
#if defined(IRODORI_HAVE_AVX_VNNI)
        pack_vnni
#else
        pack
#endif
        : pack;
    return {name, Precision::F32, pack_fn,
            bind<P, &Products::conv1d>, bind<P, &Products::conv1d_spectral>,
            bind<P, &Products::linear_group>, bind<P, &Products::conv_transpose>, snake,
            bind<P, &Products::snake_conv1d>, bind<P, &Products::snake_conv_transpose>,
            bind<P, &Products::residual_units>, attention, swiglu, sigmoid_gate, tanh_op, rms_norm_modulate,
            qk_norm_rope, add_gated, release_scratch, avx2::attention_bf16};
}

constexpr Products base{run_avx2_int8, false};
#if defined(IRODORI_HAVE_AVX_VNNI)
constexpr Products vnni{run_avx2_vnni, true};
#endif

}  // namespace

const Kernels & avx2_kernels() {
    static const Kernels k = family<base>("avx2");
    return k;
}

#if defined(IRODORI_HAVE_AVX_VNNI)
const Kernels & avx2_vnni_kernels() {
    static const Kernels k = family<vnni>("avx2-vnni");
    return k;
}
#endif

}  // namespace irodori
