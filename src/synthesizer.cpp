#include "synthesizer.h"

#include <chrono>
#include <cmath>
#include <stdexcept>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include "error.h"
#include "parallel.h"
#include "text-normalizer.h"

namespace irodori {

namespace {

constexpr size_t kMaxCaptionCache = 8;

void trim_memory() {
#if defined(__GLIBC__)
    malloc_trim(0);
#endif
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

/** find_flattening_point(): the first frame from which the window is flat, or the number of frames when none is. */
int flattening_point(const TailCut & cut, const std::vector<float> & x, int frames, int latent_dim) {
    for (int i = 0; i < frames; i++) {
        double sum = 0, squares = 0;
        for (int f = i; f < i + cut.window; f++) {
            for (int d = 0; d < latent_dim; d++) {
                const double v = f < frames ? x[(size_t) f * latent_dim + d] : 0.0;
                sum += v;
                squares += v * v;
            }
        }
        const double count = (double) cut.window * latent_dim, mean = sum / count;
        const double deviation = std::sqrt(std::max(0.0, squares / count - mean * mean));
        if (deviation < cut.std_threshold && std::fabs(mean) < cut.mean_threshold) return i;
    }
    return frames;
}

}  // namespace

void configure_low_memory_allocator() {
#if defined(__GLIBC__)
    mallopt(M_ARENA_MAX, 1);
    mallopt(M_TRIM_THRESHOLD, 4096);
    mallopt(M_MMAP_THRESHOLD, 16384);
    mallopt(M_TOP_PAD, 0);
#endif
}

const Synthesizer::CachedCondition * Synthesizer::ConditionCache::find(const std::string & key) const {
    const auto it = entries.find(key);
    return it == entries.end() ? nullptr : &it->second;
}

void Synthesizer::ConditionCache::put(const std::string & key, CachedCondition value) {
    if (entries.count(key) == 0) {
        if (order.size() >= kMaxCaptionCache) {
            entries.erase(order.front());
            order.pop_front();
        }
        order.push_back(key);
    }
    entries[key] = std::move(value);
}

Synthesizer::Synthesizer(const Gguf & model, const Kernels & kernels, MemoryMode mode)
    : m_(model), k_(kernels), mode_(mode), text_(model, kernels, mode != MemoryMode::Resident) {
    if (mode_ == MemoryMode::Low) configure_low_memory_allocator();
    sampler_config_ = read_sampler_config(m_);
    length_limits_ = read_length_limits(m_);
    sample_rate_ = (int) m_.u64("speech.sample_rate");
    codec_hop_ = (int) m_.u64("irodori-tts.codec.hop_length");
    latent_dim_ = (int) m_.u64("irodori-tts.latent_dim");
    speaker_dim_ = (int64_t) m_.u64("irodori-tts.speaker.dim");
    tail_.window = (int) m_.u64("irodori-tts.tail.window");
    tail_.std_threshold = (float) m_.f64("irodori-tts.tail.std_threshold");
    tail_.mean_threshold = (float) m_.f64("irodori-tts.tail.mean_threshold");
    tags_ = m_.boolean("irodori-tts.text.tags");
    if (has_caption()) {
        caption_prefix_ = m_.str("irodori-tts.caption.prefix");
        caption_max_tokens_ = (int64_t) m_.u64("irodori-tts.caption.max_tokens");
    }
    if (has_style()) {
        style_prefix_ = m_.str("irodori-tts.style.prefix");
        style_max_tokens_ = (int64_t) m_.u64("irodori-tts.style.max_tokens");
    }
    if (!m_.boolean("irodori-tts.duration.null_speaker")) throw std::runtime_error("the model has no null speaker, which the voice none speaks with");
    if (mode_ != MemoryMode::Low) {
        duration_.emplace(model, kernels);
        dit_.emplace(model, kernels);
        sampler_.emplace(*dit_, model);
        codec_.emplace(model, kernels);
    }
}

void Synthesizer::release_speaker_encoder() {
    speaker_.reset();
    if (mode_ != MemoryMode::Resident) {
        if (k_.release_scratch) parallel_each([&](int64_t) { k_.release_scratch(); });
        trim_memory();
    }
}

Voice Synthesizer::voice_from_latent(const std::vector<float> & latent) const {
    if (!speaker_) speaker_.emplace(m_, k_);
    Voice v;
    v.speaker = speaker_->encode(latent);
    v.tokens = (int64_t) v.speaker.size() / speaker_->dim();
    return v;
}

Voice Synthesizer::load_voice(const std::string & path) const {
    const Gguf file(path);
    if (file.str("irodori-tts-voice.codec_sha256") != m_.str("irodori-tts.codec.sha256")) {
        throw std::runtime_error(path + " was made with another codec than the model's");
    }
    if (file.str("irodori-tts-voice.source") == "embedding") {
        const Tensor & t = file.tensor("speaker");
        if (t.ne[0] != speaker_dim_) throw std::runtime_error(path + "'s speaker condition does not fit the model");
        Voice v;
        v.speaker.assign(t.f32(), t.f32() + t.elements());
        v.tokens = t.ne[1];
        return v;
    }
    const Tensor & t = file.tensor("latent");
    if (t.ne[0] != latent_dim_) throw std::runtime_error(path + "'s latent does not fit the model");
    return voice_from_latent(std::vector<float>(t.f32(), t.f32() + t.elements()));
}

void Synthesizer::release_buffers() {
    if (codec_) codec_->release_buffers();
    else if (k_.release_scratch) parallel_each([&](int64_t) { k_.release_scratch(); });
    if (dit_) dit_->release_buffers();
    trim_memory();
}

Synthesizer::Result Synthesizer::synthesize(const Request & r, const Voice & voice, int chunk_frames, const Audio & send) {
    if (chunk_frames < 0 || (chunk_frames > 0 && !send)) throw std::invalid_argument("chunked decoding needs a positive size and an audio sink");
    // The request's settings, checked as speech.cpp's Synthesizer::check() checks them, before any work.
    const bool reference = voice.tokens > 0;
    if (r.guidance && meanflow()) throw std::logic_error("a MeanFlow model takes no guidance");
    const std::string caption = has_caption() ? caption_text(r.caption, caption_prefix_) : "";
    if (caption.empty() && !caption_text(r.caption, "").empty()) {
        throw RequestError("unsupported", "this model was not trained with voice captions; choose the voice with a reference, or leave out voice_caption",
                           "voice_caption");
    }
    if (!caption.empty() && reference) {
        throw RequestError("invalid_argument", "a voice caption describes the voice of a request without a reference; give voice none or leave out voice_caption",
                           "voice_caption");
    }
    const std::string style = has_style() ? caption_text(r.style, style_prefix_) : "";
    const TailCut tail = r.tail ? *r.tail : tail_;
    if (tail.keep) {
        const char * idle = tail.window != tail_.window                 ? "tail_window_size"
                            : tail.std_threshold != tail_.std_threshold   ? "tail_std_threshold"
                            : tail.mean_threshold != tail_.mean_threshold ? "tail_mean_threshold"
                                                                          : nullptr;
        if (idle) throw RequestError("invalid_argument", std::string("keep_tail leaves the tail uncut, so ") + idle + " has no effect; leave out one of them", idle);
    }
    const int steps = r.steps > 0 ? r.steps : sampler_config_.default_steps;
    check_length_options(length_limits_, r.length);
    const std::string normalized = normalize_text(r.text);
    if (normalized.empty()) throw RequestError("invalid_argument", "the text is empty after normalization; give a text to speak", "text");
    const std::optional<std::string> untagged = !meanflow() && tags_ ? strip_tags(normalized) : std::nullopt;
    const Guidance guidance = meanflow() ? Guidance{} : Sampler::check(sampler_config_, r.guidance ? *r.guidance : sampler_config_.guidance, steps,
                                                                       {reference, !caption.empty(), !style.empty(), untagged.has_value()});

    Result out;
    auto t0 = std::chrono::steady_clock::now();
    std::optional<StageScope> scope(std::in_place, out.stages, Stage::Text);
    const std::vector<int32_t> ids = text_.ids(normalized, text_.max_tokens(), "the text");
    out.tokens = (int64_t) ids.size();
    Conditions c;
    c.text = text_.encode(ids);
    c.text_tokens = out.tokens;
    if (untagged && Sampler::tags_guided(guidance)) {
        // The text without its tags, for the branch of the guidance that leaves them out.
        const std::vector<int32_t> u = text_.ids(*untagged, text_.max_tokens(), "the text without its tags");
        c.untagged = text_.encode(u);
        c.untagged_tokens = (int64_t) u.size();
    }
    const bool streaming_text = mode_ != MemoryMode::Resident;
    const bool low = mode_ == MemoryMode::Low;
    // A caption is tokenized as it is written, after <s>, as the runtime's caption tokenizer takes it.
    if (!caption.empty()) {
        if (const CachedCondition * cached = streaming_text ? caption_cache_.find(caption) : nullptr) {
            c.caption = cached->state;
            c.caption_tokens = cached->tokens;
        } else {
            const std::vector<int32_t> ids_c = text_.ids(caption, caption_max_tokens_, "the voice caption");
            c.caption = text_.encode(ids_c, Condition::Caption);
            c.caption_tokens = (int64_t) ids_c.size();
            if (streaming_text) caption_cache_.put(caption, {c.caption, c.caption_tokens});
        }
    }
    if (!style.empty()) {
        if (const CachedCondition * cached = streaming_text ? style_cache_.find(style) : nullptr) {
            c.style = cached->state;
            c.style_tokens = cached->tokens;
        } else {
            const std::vector<int32_t> ids_s = text_.ids(style, style_max_tokens_, "the style caption");
            c.style = text_.encode(ids_s, Condition::Style);
            c.style_tokens = (int64_t) ids_s.size();
            if (streaming_text) style_cache_.put(style, {c.style, c.style_tokens});
        }
    }
    if (low) trim_memory();
    c.speaker = voice.speaker;
    c.speaker_tokens = voice.tokens;
    float predicted = 0;
    scope.emplace(out.stages, Stage::Duration);
    if (!duration_) duration_.emplace(m_, k_);
    if (!r.length.fixed()) {
        // The speaker's summary is its condition's first row, or the learned null speaker without a reference.
        predicted = Duration::sum(duration_->token_frames(ids, c.text, reference ? voice.speaker.data() : nullptr, c.caption, c.style));
    }
    const Length length = duration_->length(r.length, predicted);
    if (low) {
        duration_.reset();
        trim_memory();
    }
    out.frames = length.frames;

    scope.emplace(out.stages, Stage::Prepare);
    const size_t n = (size_t) length.frames * latent_dim_, m = guidance.speaker_noise ? voice.speaker.size() : 0;
    std::vector<float> x = r.noise, draw = r.speaker_draw;
    if (x.empty()) {
        // The runtime draws the speaker's noise after the latent's from the same generator.
        x = gaussian_noise(r.seed, n + m);
        draw.assign(x.begin() + (std::ptrdiff_t) n, x.end());
        x.resize(n);
    }
    if (x.size() != n || draw.size() != m) throw std::runtime_error("the noise given does not have the length's frames, or its speaker noise the voice's size");
    if (guidance.speaker_noise) c.speaker_noise = speaker_noise(draw, voice.speaker);
    if (!dit_) {
        dit_.emplace(m_, k_);
        sampler_.emplace(*dit_, m_);
    }
    const Dit::Prepared prepared = dit_->prepare(c);
    out.text_seconds = seconds_since(t0);

    t0 = std::chrono::steady_clock::now();
    scope.emplace(out.stages, Stage::Sampling);
    x = sampler_->sample(prepared, std::move(x), length.frames, steps, guidance, c.untagged_tokens > 0);
    if (low) {
        sampler_.reset();
        dit_.reset();
        if (k_.release_scratch) parallel_each([&](int64_t) { k_.release_scratch(); });
        trim_memory();
    }
    out.sampling_seconds = seconds_since(t0);

    int64_t samples = length.samples;
    if (!tail.keep) {
        const int flat = flattening_point(tail, x, length.frames, latent_dim_);
        if (flat > 0) samples = std::min(samples, (int64_t) flat * codec_hop_);
    }
    t0 = std::chrono::steady_clock::now();
    scope.emplace(out.stages, Stage::Codec);
    if (!codec_) codec_.emplace(m_, k_);
    // The samples before the cut depend on no frame beyond the codec's reach past it, so the rest is not decoded.
    const int64_t hop = codec_->hop(), frames = (samples + hop - 1) / hop;
    const int64_t decoded = std::min<int64_t>(length.frames, frames + codec_->reach());
    x.resize((size_t) decoded * latent_dim_);
    if (chunk_frames == 0) {
        out.samples = codec_->decode(x);
        out.samples.resize((size_t) samples);
    } else {
        for (int64_t first = 0; first < frames; first += chunk_frames) {
            const int64_t end = std::min(frames, first + chunk_frames);
            std::vector<float> part = codec_->decode_range(x, first, end);
            if (end == frames) part.resize((size_t) (samples - first * hop));
            send(part);
        }
    }
    if (low) {
        codec_->release_buffers();
        codec_.reset();
        trim_memory();
    }
    out.codec_seconds = seconds_since(t0);
    scope.reset();
    return out;
}

}  // namespace irodori
