#include "dit.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "linear.h"
#include "parallel.h"
#include "stages.h"

namespace irodori {

/*
 * The latent attends to itself, then to the text (or the text without its tags), the speaker, the voice caption and the
 * style, in one softmax over the concatenated keys. Each head's query and key get their own RMSNorm; RoPE on
 * neighbouring pairs turns only the first half of the heads, since the official model splits the head axis rather than
 * the channels. The conditions' keys carry no position. The branches of a step share every matrix product, as rows of
 * one batch, and part only in the keys each attends to.
 */

namespace {

std::vector<float> timestep_embedding(float t, int64_t dim) {
    const int64_t half = dim / 2;
    const float log_base = std::log(10000.0f);
    std::vector<float> out((size_t) dim);
    for (int64_t i = 0; i < half; i++) {
        const float frequency = 1000.0f * std::exp(-log_base * (float) i / (float) half);
        out[(size_t) i] = std::cos(t * frequency);
        out[(size_t) (half + i)] = std::sin(t * frequency);
    }
    return out;
}

const char * const kSectionWeights[] = {"text", "text", "speaker", "speaker", "caption", "style"};

}  // namespace

Dit::Dit(const Gguf & model, const Kernels & kernels) : m_(model), k_(kernels), linears_(model, kernels, kernels.precision) {
    const std::string flow = m_.str("irodori-tts.flow");
    if (flow != "meanflow" && flow != "rf_velocity") throw std::runtime_error("irodori-tts.flow is " + flow + "; only meanflow and rf_velocity are supported");
    meanflow_ = flow == "meanflow";
    dim_ = (int64_t) m_.u64("irodori-tts.dit.dim");
    heads_ = (int64_t) m_.u64("irodori-tts.dit.num_heads");
    layers_ = (int64_t) m_.u64("irodori-tts.dit.num_layers");
    timestep_dim_ = (int64_t) m_.u64("irodori-tts.dit.timestep_dim");
    latent_dim_ = (int64_t) m_.u64("irodori-tts.latent_dim");
    eps_ = (float) m_.f64("irodori-tts.norm_eps");
    theta_ = (float) m_.f64("irodori-tts.rope_theta");
    if (dim_ % heads_ != 0 || heads_ % 2 != 0) throw std::runtime_error("the DiT's heads do not divide its width in two");

    for (int i = 0; i < 3; i++) {
        linears_.add("dit.cond." + std::to_string(i));
        if (meanflow_) linears_.add("dit.delta_cond." + std::to_string(i));
    }
    linears_.add("dit.in_proj.weight", "dit.in_proj.bias");
    linears_.add("dit.out_proj.weight", "dit.out_proj.bias");
    for (int64_t i = 0; i < layers_; i++) {
        const std::string b = "dit.blk." + std::to_string(i) + ".";
        for (const char * w : {"attn_q", "attn_k", "attn_v", "attn_o", "attn_gate", "attn_k_text", "attn_v_text", "attn_k_speaker",
                               "attn_v_speaker", "ffn_gate", "ffn_up", "ffn_down"}) {
            linears_.add(b + w);
        }
        for (const char * w : {"attn_k_caption", "attn_v_caption", "attn_k_style", "attn_v_style"}) {
            if (m_.has_tensor(b + w)) linears_.add(b + w);
        }
        for (const char * ada : {"attn_ada", "ffn_ada"}) {
            for (const char * part : {"shift", "scale", "gate"}) {
                const std::string p = b + ada + "." + part;
                linears_.add(p + ".down");
                linears_.add(p + ".up.weight", p + ".up.bias");
            }
        }
    }
}

std::vector<float> Dit::condition(float t, float delta) const {
    auto mlp3 = [&](const std::string & p, std::vector<float> x) {
        for (int i = 0; i < 3; i++) {
            x = linears_.apply(p + "." + std::to_string(i), x, 1);
            if (i < 2) {
                for (float & v : x) v = silu(v);
            }
        }
        return x;
    };
    std::vector<float> c = mlp3("dit.cond", timestep_embedding(t, timestep_dim_));
    if (meanflow_) {
        const std::vector<float> d = mlp3("dit.delta_cond", timestep_embedding(delta, timestep_dim_));
        for (size_t i = 0; i < c.size(); i++) c[i] += d[i];
    }
    return c;
}

const std::vector<Dit::Modulation> & Dit::modulation(float t, float delta) {
    if (!meanflow_) delta = 0;
    const auto key = std::make_pair(t, delta);
    const auto it = modulations_.find(key);
    if (it != modulations_.end()) return it->second;
    const std::vector<float> c = condition(t, delta);
    std::vector<Modulation> mods((size_t) layers_);
    // Both AdaLN layers of a block split the same condition into shift, scale and gate, each through its own weights.
    auto part = [&](const std::string & p, int k) {
        const std::vector<float> base(c.begin() + k * dim_, c.begin() + (k + 1) * dim_);
        std::vector<float> s = base;
        for (float & v : s) v = silu(v);
        std::vector<float> out = linears_.apply(p + ".up.weight", linears_.apply(p + ".down", s, 1), 1);
        for (int64_t i = 0; i < dim_; i++) out[(size_t) i] += base[(size_t) i];
        return out;
    };
    for (int64_t i = 0; i < layers_; i++) {
        const std::string b = "dit.blk." + std::to_string(i) + ".";
        Modulation & m = mods[(size_t) i];
        m.attn_shift = part(b + "attn_ada.shift", 0);
        m.attn_scale = part(b + "attn_ada.scale", 1);
        m.attn_gate = part(b + "attn_ada.gate", 2);
        m.ffn_shift = part(b + "ffn_ada.shift", 0);
        m.ffn_scale = part(b + "ffn_ada.scale", 1);
        m.ffn_gate = part(b + "ffn_ada.gate", 2);
        for (float & v : m.attn_gate) v = std::tanh(v);
        for (float & v : m.ffn_gate) v = std::tanh(v);
    }
    // A request's steps visit each time once; the map holds one sentence's.
    if (modulations_.size() > 256) modulations_.clear();
    return modulations_.emplace(key, std::move(mods)).first->second;
}

Dit::Prepared Dit::prepare(const Conditions & c) const {
    Prepared p;
    const std::vector<float> * rows[] = {&c.text, &c.untagged, &c.speaker, &c.speaker_noise, &c.caption, &c.style};
    const int64_t tokens[] = {c.text_tokens, c.untagged_tokens, c.speaker_tokens, c.speaker_noise.empty() ? 0 : c.speaker_tokens,
                              c.caption_tokens, c.style_tokens};
    for (int s = 0; s < Prepared::Sections; s++) {
        p.tokens[s] = tokens[s];
        if (tokens[s] > 0 && !m_.has_tensor("dit.blk.0.attn_k_" + std::string(kSectionWeights[s]))) {
            throw std::logic_error(std::string("the DiT has no keys of the ") + kSectionWeights[s] + " condition");
        }
    }
    const int64_t head_dim = dim_ / heads_;
    for (int64_t i = 0; i < layers_; i++) {
        const std::string b = "dit.blk." + std::to_string(i) + ".";
        const float * k_norm = m_.tensor(b + "k_norm").f32();
        Prepared::Block block;
        for (int s = 0; s < Prepared::Sections; s++) {
            const int64_t n = tokens[s];
            if (n == 0) continue;
            const std::string name = kSectionWeights[s];
            std::vector<float> ks = linears_.apply(b + "attn_k_" + name, *rows[s], n);
            rms_norm(ks.data(), n * heads_, head_dim, eps_);
            for (int64_t r = 0; r < n * heads_; r++) {
                for (int64_t d = 0; d < head_dim; d++) ks[(size_t) (r * head_dim + d)] *= k_norm[(r % heads_) * head_dim + d];
            }
            block.k[s] = std::move(ks);
            block.v[s] = linears_.apply(b + "attn_v_" + name, *rows[s], n);
        }
        p.blocks.push_back(std::move(block));
    }
    return p;
}

std::vector<float> Dit::velocity(const std::vector<float> & x_in, int64_t s, float t, float delta, const Prepared & p,
                                 const std::vector<Branch> & branches, const SpeakerScale & scale, const Block & block) {
    if ((int64_t) x_in.size() != s * latent_dim_) throw std::logic_error("the latent is not [frames, latent_dim]");
    const std::vector<Modulation> & mods = modulation(t, delta);
    const int64_t head_dim = dim_ / heads_, half = heads_ / 2, nb = (int64_t) branches.size(), rows_all = nb * s;
    const float attention_scale = 1.0f / std::sqrt((float) head_dim);

    // RoPE's angles: frame f turns pair j of a head by f * theta^(-2j / head_dim).
    std::vector<float> cos_t((size_t) (s * head_dim / 2)), sin_t(cos_t.size());
    for (int64_t f = 0; f < s; f++) {
        for (int64_t j = 0; j < head_dim / 2; j++) {
            const float angle = (float) f * std::pow(theta_, -2.0f * (float) j / (float) head_dim);
            cos_t[(size_t) (f * head_dim / 2 + j)] = std::cos(angle);
            sin_t[(size_t) (f * head_dim / 2 + j)] = std::sin(angle);
        }
    }
    auto rows = [&](const auto & f) {
        parallel_for((rows_all + 15) / 16, [&](int64_t c) {
            for (int64_t r = c * 16; r < std::min(rows_all, c * 16 + 16); r++) f(r);
        });
    };
    // A row of queries or keys: each head normed and weighted, then the first half of the heads turned.
    auto heads_of = [&](float * a, int64_t f, const float * w) {
        rms_norm(a, heads_, head_dim, eps_);
        for (int64_t e = 0; e < dim_; e++) a[e] *= w[e];
        for (int64_t h = 0; h < half; h++) {
            float * v = a + h * head_dim;
            for (int64_t j = 0; j < head_dim / 2; j++) {
                const float c = cos_t[(size_t) (f * head_dim / 2 + j)], sn = sin_t[(size_t) (f * head_dim / 2 + j)];
                const float x0 = v[2 * j], x1 = v[2 * j + 1];
                v[2 * j] = x0 * c - x1 * sn;
                v[2 * j + 1] = x0 * sn + x1 * c;
            }
        }
    };
    auto modulate = [&](const std::vector<float> & x, const std::vector<float> & shift, const std::vector<float> & scl, std::vector<float> & h) {
        h.resize(x.size());
        rows([&](int64_t r) {
            const float * xr = &x[(size_t) (r * dim_)];
            float * hr = &h[(size_t) (r * dim_)];
            const float norm = rms_scale(xr, dim_, eps_);
            for (int64_t i = 0; i < dim_; i++) hr[i] = (xr[i] * norm) * (scl[(size_t) i] + 1.0f) + shift[(size_t) i];
        });
    };
    auto add_gated = [&](std::vector<float> & x, const std::vector<float> & d, const std::vector<float> & gate) {
        rows([&](int64_t r) {
            for (int64_t c = 0; c < dim_; c++) x[(size_t) (r * dim_ + c)] += d[(size_t) (r * dim_ + c)] * gate[(size_t) c];
        });
    };
    // The sections each branch attends to after the latent's own keys, in the official order.
    std::vector<std::vector<int>> sections((size_t) nb);
    int64_t capacity = rows_all;
    for (int64_t b = 0; b < nb; b++) {
        const Branch & br = branches[(size_t) b];
        std::vector<int> & list = sections[(size_t) b];
        if (br.text) list.push_back(br.tags || p.tokens[Prepared::Untagged] == 0 ? Prepared::Text : Prepared::Untagged);
        if (br.speaker == Branch::Speaker::Kept) list.push_back(Prepared::Speaker);
        if (br.speaker == Branch::Speaker::Noise) list.push_back(Prepared::SpeakerNoise);
        if (br.caption) list.push_back(Prepared::Caption);
        if (br.style) list.push_back(Prepared::Style);
        if (br.speaker == Branch::Speaker::Noise && p.tokens[Prepared::SpeakerNoise] == 0) throw std::logic_error("a branch attends to speaker noise that was not given");
        int64_t end = (b + 1) * s;
        for (int section : list) end += p.tokens[section];
        capacity = std::max(capacity, end);
    }

    std::vector<float> x = linears_.apply("dit.in_proj.weight", x_in, s);
    x.resize((size_t) (rows_all * dim_));
    for (int64_t b = 1; b < nb; b++) std::copy_n(x.begin(), s * dim_, x.begin() + b * s * dim_);
    std::vector<float> y(x.size());
    // Each layer writes the same shapes. After attention, k can hold the gate and q either residual update.
    std::vector<float> h, q, k, v, a, u;
    k.reserve((size_t) (capacity * dim_));
    v.reserve((size_t) (capacity * dim_));
    auto apply = [&](const std::string & name, const std::vector<float> & in, std::vector<float> & out) {
        linears_.apply_into(name, in, rows_all, out);
    };
    for (int64_t i = 0; i < layers_; i++) {
        const std::string b = "dit.blk." + std::to_string(i) + ".";
        const Modulation & m = mods[(size_t) i];
        const Prepared::Block & pb = p.blocks[(size_t) i];
        modulate(x, m.attn_shift, m.attn_scale, h);
        apply(b + "attn_q", h, q);
        apply(b + "attn_k", h, k);
        apply(b + "attn_v", h, v);
        const float * q_norm = m_.tensor(b + "q_norm").f32(), * k_norm = m_.tensor(b + "k_norm").f32();
        rows([&](int64_t r) {
            heads_of(&q[(size_t) (r * dim_)], r % s, q_norm);
            heads_of(&k[(size_t) (r * dim_)], r % s, k_norm);
        });
        const bool scaling = i < scale.layers && scale.factor != 1;
        // Consume branches from the end so their conditions can overwrite only keys and values already used.
        for (int64_t br = nb - 1; br >= 0; br--) {
            const size_t start = (size_t) (br * s * dim_);
            k.resize(start + s * dim_);
            v.resize(k.size());
            for (int section : sections[(size_t) br]) {
                const size_t from = k.size();
                k.insert(k.end(), pb.k[section].begin(), pb.k[section].end());
                v.insert(v.end(), pb.v[section].begin(), pb.v[section].end());
                if (scaling && (section == Prepared::Speaker || section == Prepared::SpeakerNoise)) {
                    for (size_t e = from; e < k.size(); e++) {
                        k[e] *= scale.factor;
                        v[e] *= scale.factor;
                    }
                }
            }
            const int64_t tokens = (int64_t) (k.size() - start) / dim_;
            count_macs(2.0 * s * tokens * dim_);
            k_.attention(q.data() + start, s, k.data() + start, v.data() + start, tokens, heads_, head_dim, attention_scale, y.data() + start);
        }
        apply(b + "attn_gate", h, k);
        k_.sigmoid_gate(y.data(), k.data(), (int64_t) y.size());
        apply(b + "attn_o", y, q);
        add_gated(x, q, m.attn_gate);

        modulate(x, m.ffn_shift, m.ffn_scale, h);
        apply(b + "ffn_gate", h, a);
        apply(b + "ffn_up", h, u);
        k_.swiglu(a.data(), u.data(), (int64_t) a.size());
        apply(b + "ffn_down", a, q);
        add_gated(x, q, m.ffn_gate);
        if (block) block((int) i, x);
    }
    const float * out_norm = m_.tensor("dit.out_norm").f32();
    rows([&](int64_t r) {
        float * xr = &x[(size_t) (r * dim_)];
        rms_norm(xr, 1, dim_, eps_);
        for (int64_t c = 0; c < dim_; c++) xr[c] *= out_norm[c];
    });
    return linears_.apply("dit.out_proj.weight", x, rows_all);
}

}  // namespace irodori
