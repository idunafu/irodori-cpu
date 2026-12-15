#pragma once

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "gguf.h"
#include "kernels.h"

namespace irodori {

/** The decoder of Semantic-DACVAE-Japanese-32dim: a latent of 25 frames a second to 48 kHz samples. */
class Codec {
public:
    Codec(const Gguf & model, const Kernels & kernels);

    /** Called with each stage's output, [T, C] time-major, for checks. */
    using Stage = std::function<void(const std::string & name, const float * x, int64_t t, int64_t c)>;

    /** The samples of latent[frames, 32], decoded at once: frames * hop of them. One call at a time, as it keeps buffers. */
    std::vector<float> decode(const std::vector<float> & latent, const Stage & stage = nullptr) const;

    /** Decodes latent frames [first, end) using surrounding context from the same utterance, bit-identical to decode(). */
    std::vector<float> decode_range(const std::vector<float> & latent, int64_t first, int64_t end) const;

    /** Frees the decoder's persistent buffers and per-thread chunk/kernel scratch. */
    void release_buffers();

    /** The latent frames on either side of a frame that its samples depend on. */
    int reach() const { return reach_; }

    int latent_dim() const { return latent_dim_; }
    int hop() const { return hop_; }
    int sample_rate() const { return sample_rate_; }

private:
    struct Conv {
        Packed w;
        std::vector<float> bias;
        int64_t in, out, k;
    };
    struct SnakeParams {
        std::vector<float> alpha, inv_alpha;
    };

    void add_conv(const std::string & name);
    void add_snake(const std::string & name);
    const Conv & conv(const std::string & name) const;
    Snake snake(const std::string & name) const;
    std::vector<float> decode_range(const std::vector<float> & latent, int64_t first, int64_t end, const Stage & stage) const;

    const Gguf & m_;
    const Kernels & k_;
    int latent_dim_, hop_, sample_rate_, reach_ = 0;
    std::vector<int64_t> rates_;
    size_t split_block_ = 0;
    std::vector<int64_t> halo_in_;  // halo needed in input frames of each block (and conv_out at rates_.size())
    std::map<std::string, Conv> convs_;
    std::map<std::string, SnakeParams> snakes_;
    mutable std::unique_ptr<float[]> buffers_[2];  // decode's, [kept_] each
    mutable int64_t kept_ = 0;
};

}  // namespace irodori
