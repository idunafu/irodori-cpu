#include "codec.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>

#include "parallel.h"
#include "stages.h"

namespace irodori {

namespace {

constexpr int kResidualUnits = 3;

thread_local std::unique_ptr<float[]> t_chunk_buf[2];
thread_local int64_t t_chunk_cap = 0;

}  // namespace

Codec::Codec(const Gguf & model, const Kernels & kernels) : m_(model), k_(kernels) {
    latent_dim_ = (int) m_.u64("irodori-tts.latent_dim");
    hop_ = (int) m_.u64("irodori-tts.codec.hop_length");
    sample_rate_ = (int) m_.u64("speech.sample_rate");
    rates_ = m_.ints("irodori-tts.codec.decoder_rates");
    int64_t product = 1;
    for (int64_t r : rates_) {
        if (r % 2 != 0) throw std::runtime_error("the decoder's rates must be even, as its transposed convolutions pad by half");
        product *= r;
    }
    if (product != hop_) throw std::runtime_error("the decoder's rates do not multiply to its hop");
    add_conv("codec.dec.in_proj");
    add_conv("codec.dec.conv_in");
    for (size_t b = 0; b < rates_.size(); b++) {
        const std::string blk = "codec.dec.blk." + std::to_string(b);
        add_snake(blk + ".snake");
        add_conv(blk + ".up");
        for (int j = 0; j < kResidualUnits; j++) {
            const std::string res = blk + ".res." + std::to_string(j);
            add_snake(res + ".snake1");
            add_conv(res + ".conv1");
            add_snake(res + ".snake2");
            add_conv(res + ".conv2");
        }
    }
    add_snake("codec.dec.out_snake");
    add_conv("codec.dec.conv_out");

    // From the last layer to the first, the samples beyond a frame's own that a layer's output depends on: a convolution
    // of width k and dilation d adds (k - 1) d / 2, and a transposed convolution of stride s, which gives each half of an
    // output frame from its input frame and one neighbour, turns r samples into ceil((r + s / 2) / s) input frames.
    halo_in_.resize(rates_.size() + 1);
    int64_t reach = (conv("codec.dec.conv_out").k - 1) / 2;
    halo_in_[rates_.size()] = reach;
    for (size_t b = rates_.size(); b-- > 0;) {
        const std::string blk = "codec.dec.blk." + std::to_string(b);
        for (int j = 0, dilation = 1; j < kResidualUnits; j++, dilation *= 3) {
            reach += (conv(blk + ".res." + std::to_string(j) + ".conv1").k - 1) * dilation / 2;
            reach += (conv(blk + ".res." + std::to_string(j) + ".conv2").k - 1) / 2;
        }
        reach = (reach + rates_[b] / 2 + rates_[b] - 1) / rates_[b];
        halo_in_[b] = reach;
    }
    reach_ = (int) (reach + (conv("codec.dec.conv_in").k - 1) / 2 + (conv("codec.dec.in_proj").k - 1) / 2);
    // The last blocks (blk.2, blk.3, conv_out and tanh on v5, 76% of the codec's time and about 18 MB of float32
    // activations a second of speech) run in time chunks that stay in the cache, from the first block whose upsampling
    // to the end is at most 32 and whose halo is at most 16 frames (idunafu, Ryzen 9 9950X, 2026-12-14).
    split_block_ = rates_.size();
    for (size_t b = 1; b < rates_.size(); b++) {
        int64_t stride = 1;
        for (size_t k = b; k < rates_.size(); k++) stride *= rates_[k];
        if (stride <= 32 && halo_in_[b] <= 16) {
            split_block_ = b;
            break;
        }
    }
}

void Codec::add_snake(const std::string & name) {
    const Tensor & alpha = m_.tensor(name + ".alpha");
    const Tensor & inv = m_.tensor(name + ".inv_alpha");
    const float * a = alpha.f32(), * ia = inv.f32();
    snakes_.emplace(name, SnakeParams{{a, a + alpha.elements()}, {ia, ia + inv.elements()}});
}

void Codec::add_conv(const std::string & name) {
    const Tensor & w = m_.tensor(name + ".weight");
    if (w.ne.size() != 3) throw std::runtime_error(name + ".weight is not [in, out, k]");
    Conv & c = convs_[name];
    c.in = w.ne[0];
    c.out = w.ne[1];
    c.k = w.ne[2];
    const Tensor & bias = m_.tensor(name + ".bias");
    const float * b = bias.f32();
    c.bias.assign(b, b + bias.elements());
    k_.pack({w.type, w.data, c.in, c.out, c.k}, format_for(k_.precision, w.type, name + ".weight"), c.w);
    if (c.w.values != w.data) m_.release(w);
}

const Codec::Conv & Codec::conv(const std::string & name) const {
    const auto it = convs_.find(name);
    if (it == convs_.end()) throw std::logic_error(name + " was not loaded");
    return it->second;
}

Snake Codec::snake(const std::string & name) const {
    const SnakeParams & s = snakes_.at(name);
    return {s.alpha.data(), s.inv_alpha.data()};
}

void Codec::release_buffers() {
    for (auto & b : buffers_) b.reset();
    kept_ = 0;
    parallel_each([&](int64_t) {
        for (auto & b : t_chunk_buf) b.reset();
        t_chunk_cap = 0;
        if (k_.release_scratch) k_.release_scratch();
    });
}

std::vector<float> Codec::decode(const std::vector<float> & latent, const Stage & stage) const {
    if (latent.size() % latent_dim_ != 0) throw std::runtime_error("the latent is not whole frames");
    return decode_range(latent, 0, (int64_t) latent.size() / latent_dim_, stage);
}

std::vector<float> Codec::decode_range(const std::vector<float> & latent, int64_t first, int64_t end) const {
    return decode_range(latent, first, end, nullptr);
}

std::vector<float> Codec::decode_range(const std::vector<float> & latent, int64_t first, int64_t end, const Stage & stage) const {
    if (latent.size() % latent_dim_ != 0) throw std::runtime_error("the latent is not whole frames");
    const int64_t frames = (int64_t) latent.size() / latent_dim_;
    if (first < 0 || end < first || end > frames) throw std::out_of_range("invalid codec frame range");
    if (first == end) return {};
    // Clip at true utterance edges, where each layer pads independently, and trim unused halo before each upsampler.
    struct Window {
        int64_t start, size;
    };
    auto window = [&](int64_t scale, int64_t reach) -> Window {
        const int64_t start = std::max<int64_t>(0, first * scale - reach);
        return {start, std::min(frames * scale, end * scale + reach) - start};
    };
    const Window input = window(1, reach_);
    int64_t t = input.size, origin = input.start;
    const Conv & in_proj = conv("codec.dec.in_proj");
    if (in_proj.in != latent_dim_) throw std::runtime_error("codec.dec.in_proj does not read the latent");
    const Conv & conv_in = conv("codec.dec.conv_in");
    const size_t prefix_blocks = (!stage && split_block_ < rates_.size()) ? split_block_ : rates_.size();
    std::vector<Window> inputs(prefix_blocks);
    int64_t most = t * std::max(in_proj.out, conv_in.out);
    int64_t prefix_scale = 1;
    for (size_t b = 0; b < prefix_blocks; b++) {
        inputs[b] = window(prefix_scale, halo_in_[b]);
        most = std::max(most, inputs[b].size * rates_[b] * conv("codec.dec.blk." + std::to_string(b) + ".up").out);
        prefix_scale *= rates_[b];
    }
    // Two buffers of the largest unchunked layer's output, reused by every layer and left uninitialized, since each
    // kernel writes all of its output: a zero-filled vector for each layer took 23% of the codec's time at int8 under
    // 1.5 CPUs. They are kept between sentences and grown as needed: allocated for each, they were faulted in afresh, 5%
    // of the codec's time there (2026-12-13).
    if (most > kept_) {
        for (auto & b : buffers_) b.reset(new float[(size_t) most]);
        kept_ = most;
    }
    float * x = buffers_[0].get();
    float * a = buffers_[1].get();
    auto run = [&](const Conv & c, const float * in, float * y) {
        count_macs((double) t * c.in * c.out * c.k);
        k_.conv1d(in, t, c.w, c.bias.data(), 1, y);
    };
    // The snake of `in`, then the convolution; work takes the snake where the products multiply float32.
    auto snake_run = [&](const Snake & s, const Conv & c, const float * in, float * work, float * y) {
        count_macs((double) t * c.in * c.out * c.k);
        k_.snake_conv1d(in, t, s, work, c.w, c.bias.data(), 1, y);
    };
    auto report = [&](const char * name, const float * y, int64_t c) {
        if (stage) stage(name, y, t, c);
    };

    run(in_proj, latent.data() + origin * latent_dim_, a);
    report("codec_in", a, in_proj.out);
    run(conv_in, a, x);
    int64_t c = conv_in.out;
    report("codec_conv_in", x, c);

    for (size_t b = 0; b < prefix_blocks; b++) {
        const std::string blk = "codec.dec.blk." + std::to_string(b);
        const Conv & up = conv(blk + ".up");
        if (up.in != c || up.k != 2 * rates_[b]) throw std::runtime_error(blk + ".up does not fit its input or its rate");
        float * in = x + (inputs[b].start - origin) * c;
        t = inputs[b].size;
        origin = inputs[b].start * rates_[b];
        count_macs((double) t * rates_[b] * 2 * c * up.out);
        k_.snake_conv_transpose(in, t, snake(blk + ".snake"), in, up.w, up.bias.data(), rates_[b], a);
        std::swap(x, a);
        t *= rates_[b];
        c = up.out;
        ResidualUnit units[kResidualUnits];
        for (int j = 0, dilation = 1; j < kResidualUnits; j++, dilation *= 3) {
            const std::string res = blk + ".res." + std::to_string(j);
            const Conv & conv1 = conv(res + ".conv1"), & conv2 = conv(res + ".conv2");
            count_macs((double) t * (conv1.in * conv1.out * conv1.k + conv2.in * conv2.out * conv2.k));
            units[j] = {snake(res + ".snake1"), &conv1.w, conv1.bias.data(), dilation, snake(res + ".snake2"), &conv2.w, conv2.bias.data()};
        }
        if (k_.residual_units(x, t, units, kResidualUnits, a) == a) std::swap(x, a);
        report(("codec_block" + std::to_string(b)).c_str(), x, c);
    }

    const Conv & out = conv("codec.dec.conv_out");
    if (out.out != 1) throw std::runtime_error("codec.dec.conv_out does not give one channel");
    if (prefix_blocks == rates_.size()) {
        const Window out_win = window(hop_, halo_in_[rates_.size()]);
        float * in = x + (out_win.start - origin) * c;
        t = out_win.size;
        origin = out_win.start;
        std::vector<float> raw((size_t) t);
        snake_run(snake("codec.dec.out_snake"), out, in, in, raw.data());
        const int64_t trim = first * hop_ - origin;
        const int64_t want = (end - first) * hop_;
        if (trim == 0 && t == want) {
            k_.tanh(raw.data(), want);
            return raw;
        }
        std::vector<float> samples(raw.begin() + trim, raw.begin() + trim + want);
        k_.tanh(samples.data(), want);
        return samples;
    }

    // Prepare the suffix blocks' metadata and count the wanted range's multiply-adds once.
    struct SuffixBlock {
        int64_t rate;
        Snake up_snake;
        const Conv * up;
        ResidualUnit units[kResidualUnits];
    };
    const int64_t rel_lo = first * prefix_scale - origin;
    const int64_t rel_hi = end * prefix_scale - origin;
    const int64_t want_t = rel_hi - rel_lo;
    std::vector<SuffixBlock> suffix;
    int64_t suffix_t = want_t, suffix_c = c;
    for (size_t b = prefix_blocks; b < rates_.size(); b++) {
        const std::string blk = "codec.dec.blk." + std::to_string(b);
        const Conv & up = conv(blk + ".up");
        if (up.in != suffix_c || up.k != 2 * rates_[b]) throw std::runtime_error(blk + ".up does not fit its input or its rate");
        count_macs((double) suffix_t * rates_[b] * 2 * suffix_c * up.out);
        suffix_t *= rates_[b];
        suffix_c = up.out;
        SuffixBlock sb{rates_[b], snake(blk + ".snake"), &up, {}};
        for (int j = 0, dilation = 1; j < kResidualUnits; j++, dilation *= 3) {
            const std::string res = blk + ".res." + std::to_string(j);
            const Conv & conv1 = conv(res + ".conv1"), & conv2 = conv(res + ".conv2");
            count_macs((double) suffix_t * (conv1.in * conv1.out * conv1.k + conv2.in * conv2.out * conv2.k));
            sb.units[j] = {snake(res + ".snake1"), &conv1.w, conv1.bias.data(), dilation, snake(res + ".snake2"), &conv2.w, conv2.bias.data()};
        }
        suffix.push_back(sb);
    }
    count_macs((double) suffix_t * out.in * out.out * out.k);
    const Snake out_snake = snake("codec.dec.out_snake");

    // Choose a time chunk in prefix_blocks' output frames that keeps all threads' working buffers inside L3 while
    // keeping halo overlap small, and round the chunk count to a multiple of threads() so every thread gets the same
    // number of balanced chunks with no tail stall. Each thread keeps its two chunk buffers (about 2.5 MB each at 384
    // frames) for the run.
    const int64_t halo0 = halo_in_[prefix_blocks];
    const int64_t workers = std::max<int64_t>(1, threads());
    const int64_t max_chunk = workers >= 6 ? 256 : 384;
    int64_t n_chunks = std::max<int64_t>(1, (want_t + max_chunk - 1) / max_chunk);
    if (workers > 1 && want_t >= 64 * workers) {
        n_chunks = std::max(2 * workers, (n_chunks + workers - 1) / workers * workers);
        n_chunks = std::min(n_chunks, std::max<int64_t>(workers, want_t / 128));
        if (n_chunks > workers) n_chunks = (n_chunks / workers) * workers;
    }
    const int64_t chunk_max_in = (want_t + n_chunks - 1) / n_chunks;
    int64_t max_chunk_elems = (chunk_max_in + 2 * halo0) * c;
    {
        int64_t max_len = chunk_max_in + 2 * halo0;
        for (size_t i = 0; i < suffix.size(); i++) {
            max_len *= suffix[i].rate;
            max_chunk_elems = std::max(max_chunk_elems, max_len * suffix[i].up->out);
        }
    }

    std::vector<float> samples((size_t) suffix_t);
    const float * base_x = x;
    parallel_for(n_chunks, [&](int64_t ch) {
        if (max_chunk_elems > t_chunk_cap) {
            for (auto & b : t_chunk_buf) b.reset(new float[(size_t) max_chunk_elems]);
            t_chunk_cap = max_chunk_elems;
        }
        float * ca = t_chunk_buf[0].get();
        float * cb = t_chunk_buf[1].get();
        const int64_t i0 = rel_lo + ch * want_t / n_chunks;
        const int64_t i1 = rel_lo + (ch + 1) * want_t / n_chunks;
        int64_t want_lo = i0, want_hi = i1, out_base = rel_lo, full_T = t;
        int64_t cur_lo = std::max<int64_t>(0, want_lo - halo0);
        int64_t cur_hi = std::min<int64_t>(full_T, want_hi + halo0);
        const float * cur_ptr = base_x + cur_lo * c;
        float * active_buf = nullptr;  // which of ca/cb cur_ptr points into (nullptr for base_x)
        int64_t cur_c = c;

        for (size_t i = 0; i < suffix.size(); i++) {
            const SuffixBlock & sb = suffix[i];
            const int64_t len = cur_hi - cur_lo;
            // For the first block, base_x is shared across threads, so stage f32 snake in cb and write up to ca.
            float * dst = active_buf == ca ? cb : ca;
            float * work = active_buf ? const_cast<float *>(cur_ptr) : cb;
            k_.snake_conv_transpose(cur_ptr, len, sb.up_snake, work, sb.up->w, sb.up->bias.data(), sb.rate, dst);
            cur_lo *= sb.rate;
            cur_hi *= sb.rate;
            want_lo *= sb.rate;
            want_hi *= sb.rate;
            out_base *= sb.rate;
            full_T *= sb.rate;
            cur_c = sb.up->out;

            float * other = dst == ca ? cb : ca;
            float * res_out = k_.residual_units(dst, cur_hi - cur_lo, sb.units, kResidualUnits, other);
            // Trim to the exact halo needed by the next block (or conv_out) to eliminate unnecessary halo work.
            const int64_t next_halo = halo_in_[prefix_blocks + i + 1];
            const int64_t next_lo = std::max<int64_t>(0, want_lo - next_halo);
            const int64_t next_hi = std::min<int64_t>(full_T, want_hi + next_halo);
            cur_ptr = res_out + (next_lo - cur_lo) * cur_c;
            active_buf = res_out;
            cur_lo = next_lo;
            cur_hi = next_hi;
        }

        float * out_buf = active_buf == ca ? cb : ca;
        k_.snake_conv1d(cur_ptr, cur_hi - cur_lo, out_snake, const_cast<float *>(cur_ptr), out.w, out.bias.data(), 1, out_buf);
        const int64_t out_n = want_hi - want_lo;
        float * dst_samples = samples.data() + (want_lo - out_base);
        std::memcpy(dst_samples, out_buf + (want_lo - cur_lo), (size_t) out_n * sizeof(float));
        k_.tanh(dst_samples, out_n);
    });
    return samples;
}

}  // namespace irodori
