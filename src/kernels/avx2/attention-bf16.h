#pragma once

#include <stdexcept>
#include <vector>

#include "attention.h"

namespace irodori::avx2 {

// Keys: per block of 16 keys and pair of dimensions p, 16 words (key i's (d 2p, d 2p+1)), so that a query's pair
// broadcast meets 8 keys per widened BF16 dot product. Values: per pair of keys and dimension d, the word
// (v[2j][d], v[2j+1][d]).
inline thread_local std::vector<uint32_t> t_ab_keys, t_ab_kt, t_ab_vt;
inline thread_local std::vector<float> t_ab_s;
inline thread_local std::vector<uint32_t> t_ab_e;

inline __m256i bf16_words(const float * x, __m256 scale) {
    const __m256 lo = _mm256_mul_ps(_mm256_loadu_ps(x), scale);
    const __m256 hi = _mm256_mul_ps(_mm256_loadu_ps(x + 8), scale);
    return pair_bf16(hi, lo);
}

inline void pack_head_kv_bf16(const KvSegment * segs, int n_segs, int64_t width, int64_t h, int64_t head_dim, int64_t padded,
                              uint32_t * keys, uint32_t * kt, uint32_t * vt) {
    const int64_t pairs = head_dim / 2;
    int64_t j = 0;
    for (int s = 0; s < n_segs; s++) {
        const KvSegment & seg = segs[s];
        const __m256 sc = _mm256_set1_ps(seg.scale);
        for (int64_t i = 0; i < seg.len; i++, j++) {
            const float * kj = seg.k + i * width + h * head_dim;
            for (int64_t d = 0; d < head_dim; d += 16) {
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(keys + j * pairs + d / 2), bf16_words(kj + d, sc));
            }
            const float * vj = seg.v + i * width + h * head_dim;
            const int shift = (j & 1) ? 16 : 0;
            uint32_t * vw = vt + (j / 2) * head_dim;
            for (int64_t d = 0; d < head_dim; d += 8) {
                const __m128i b = narrow(_mm256_mul_ps(_mm256_loadu_ps(vj + d), sc));
                const __m256i w = _mm256_sll_epi32(_mm256_cvtepu16_epi32(b), _mm_cvtsi32_si128(shift));
                if (shift) {
                    const __m256i prev = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(vw + d));
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(vw + d), _mm256_or_si256(prev, w));
                } else {
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(vw + d), w);
                }
            }
        }
    }
    const int64_t n_kv = j;
    for (; j < padded; j++) {
        for (int64_t p = 0; p < pairs; p++) keys[j * pairs + p] = 0;
    }
    if (n_kv % 2) {
        uint32_t * vw = vt + (n_kv / 2) * head_dim;
        for (int64_t d = 0; d < head_dim; d++) vw[d] &= 0xffffu;
    }
    // [key][pair] to [block of 16][pair][key], 8 keys and 8 pairs at a time.
    for (int64_t g = 0; g < padded / 8; g++) {
        const int64_t block = g / 2, half = g % 2;
        for (int64_t p0 = 0; p0 < pairs; p0 += 8) {
            transpose8x8<false>(reinterpret_cast<const float *>(keys + g * 8 * pairs + p0), pairs,
                                reinterpret_cast<float *>(kt + (block * pairs + p0) * 16 + half * 8), 16, _mm256_set1_ps(1.0f));
        }
    }
}

template <int R>
inline void weigh_values_bf16_16(const uint32_t * const * e, int64_t nr, const uint32_t * vt, int64_t n_pairs,
                                 int64_t head_dim, int64_t d_off, const float * inv, float * const * y) {
    __m256 out0[R], out1[R];
    IRODORI_AVX2_UNROLL for (int r = 0; r < R; r++) out0[r] = out1[r] = _mm256_setzero_ps();
    for (int64_t j = 0; j < n_pairs; j++) {
        const uint32_t * vp = vt + j * head_dim + d_off;
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(vp));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(vp + 8));
        IRODORI_AVX2_UNROLL for (int r = 0; r < R; r++) {
            const __m256i p = _mm256_set1_epi32((int) e[r][j]);
            out0[r] = dot_bf16(out0[r], p, v0);
            out1[r] = dot_bf16(out1[r], p, v1);
        }
    }
    IRODORI_AVX2_UNROLL for (int r = 0; r < R; r++) {
        if (r >= nr) break;
        const __m256 scale = _mm256_set1_ps(inv[r]);
        _mm256_storeu_ps(y[r] + d_off, _mm256_mul_ps(out0[r], scale));
        _mm256_storeu_ps(y[r] + d_off + 8, _mm256_mul_ps(out1[r], scale));
    }
}

inline void score_and_weigh_bf16(const float * q, int64_t r0, int64_t nr, int64_t width, int64_t h, int64_t head_dim,
                                 float scale, const uint32_t * kt, const uint32_t * vt, int64_t n_kv, int64_t padded,
                                 float * s, uint32_t * e, float * y) {
    constexpr int64_t kQ = 6, kKeys = 16;
    const int64_t pairs = head_dim / 2;
    alignas(32) uint32_t ql[kQ * 32];
    const __m256 sc = _mm256_set1_ps(scale);
    for (int64_t rr = 0; rr < kQ; rr++) {
        const float * src = q + (r0 + std::min(rr, nr - 1)) * width + h * head_dim;
        for (int64_t d = 0; d < head_dim; d += 16) {
            _mm256_store_si256(reinterpret_cast<__m256i *>(ql + rr * pairs + d / 2), bf16_words(src + d, sc));
        }
    }
    for (int64_t j = 0; j < padded; j += kKeys) {
        __m256 acc0[kQ], acc1[kQ];
        IRODORI_AVX2_UNROLL for (int rr = 0; rr < kQ; rr++) acc0[rr] = acc1[rr] = _mm256_setzero_ps();
        const uint32_t * block = kt + j * pairs;
        for (int64_t p = 0; p < pairs; p++) {
            const __m256i k0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(block + p * kKeys));
            const __m256i k1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(block + p * kKeys + 8));
            IRODORI_AVX2_UNROLL for (int rr = 0; rr < kQ; rr++) {
                const __m256i x = _mm256_set1_epi32((int) ql[rr * pairs + p]);
                acc0[rr] = dot_bf16(acc0[rr], x, k0);
                acc1[rr] = dot_bf16(acc1[rr], x, k1);
            }
        }
        IRODORI_AVX2_UNROLL for (int rr = 0; rr < kQ; rr++) {
            _mm256_storeu_ps(s + rr * padded + j, acc0[rr]);
            _mm256_storeu_ps(s + rr * padded + j + 8, acc1[rr]);
        }
    }
    float inv[kQ];
    uint16_t * eh = reinterpret_cast<uint16_t *>(e);
    for (int64_t rr = 0; rr < nr; rr++) {
        float * sr = s + rr * padded;
        uint16_t * er = eh + rr * padded;
        __m256 most = _mm256_set1_ps(-INFINITY);
        int64_t j = 0;
        for (; j + 8 <= n_kv; j += 8) most = _mm256_max_ps(most, _mm256_loadu_ps(sr + j));
        float m_scalar = hmax_ps(most);
        for (; j < n_kv; j++) m_scalar = std::max(m_scalar, sr[j]);
        const __m256 m = _mm256_set1_ps(m_scalar);
        __m256 sum = _mm256_setzero_ps();
        for (j = 0; j < padded; j += 8) {
            const int64_t rem = n_kv - j;
            __m256 ev = _mm256_setzero_ps();
            if (rem >= 8) {
                ev = exp_ps(_mm256_sub_ps(_mm256_loadu_ps(sr + j), m));
            } else if (rem > 0) {
                ev = _mm256_and_ps(exp_ps(_mm256_sub_ps(_mm256_loadu_ps(sr + j), m)), _mm256_castsi256_ps(lanes8(rem)));
            }
            const __m128i b = narrow(ev);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(er + j), b);
            sum = _mm256_add_ps(sum, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16)));
        }
        inv[rr] = 1.0f / hsum_ps(sum);
    }
    const int64_t n_pairs = (n_kv + 1) / 2;
    const uint32_t * er[kQ];
    float * yr[kQ];
    for (int64_t rr = 0; rr < kQ; rr++) {
        const int64_t r = std::min(rr, nr - 1);
        er[rr] = e + r * (padded / 2);
        yr[rr] = y + (r0 + r) * width + h * head_dim;
    }
    for (int64_t d = 0; d < head_dim; d += 16) {
        weigh_values_bf16_16<kQ>(er, nr, vt, n_pairs, head_dim, d, inv, yr);
    }
}

inline void attention_bf16(const float * q, int64_t n_q, const KvSegment * segs, int n_segs, int64_t heads, int64_t head_dim,
                           float scale, float * y) {
    if (head_dim != 32 && head_dim != 64) throw std::logic_error("the BF16 attention takes heads of 32 or 64 values");
    int64_t n_kv = 0;
    for (int s = 0; s < n_segs; s++) n_kv += segs[s].len;
    constexpr int64_t kQ = 6, kKeys = 16;
    const int64_t width = heads * head_dim, padded = (n_kv + kKeys - 1) / kKeys * kKeys, pairs = head_dim / 2;
    parallel_for(heads, [&](int64_t h) {
        auto & keys = t_ab_keys, & kt = t_ab_kt, & vt = t_ab_vt;
        auto & s = t_ab_s;
        auto & e = t_ab_e;
        keys.resize((size_t) (padded * pairs));
        kt.resize((size_t) (padded * pairs));
        vt.assign((size_t) (padded / 2 * head_dim), 0u);
        s.resize((size_t) (kQ * padded));
        e.resize((size_t) (kQ * padded / 2));
        pack_head_kv_bf16(segs, n_segs, width, h, head_dim, padded, keys.data(), kt.data(), vt.data());
        for (int64_t r0 = 0; r0 < n_q; r0 += kQ) {
            score_and_weigh_bf16(q, r0, std::min(kQ, n_q - r0), width, h, head_dim, scale, kt.data(), vt.data(), n_kv, padded,
                                 s.data(), e.data(), y);
        }
    });
}

inline void release_bf16_attention() {
    std::vector<uint32_t>().swap(t_ab_keys);
    std::vector<uint32_t>().swap(t_ab_kt);
    std::vector<uint32_t>().swap(t_ab_vt);
    std::vector<float>().swap(t_ab_s);
    std::vector<uint32_t>().swap(t_ab_e);
}

}  // namespace irodori::avx2
