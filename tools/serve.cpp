// The commands worker and say.
//
//   irodori-cpu worker MODEL [--add-voice NAME=FILE]... [--codec-chunk-frames N] [--idle-release-seconds N] [--memory-mode resident|balanced|low] [--threads N] [--precision f32|bf16|int8] [request options]
//   irodori-cpu say MODEL --text TEXT -o OUT.wav [--voice FILE|none] [--memory-mode resident|balanced|low] [--threads N] [--precision P] [request options]
//
// The worker reads JSON Lines on stdin and answers on stdout as speech.cpp's `speech worker` does for synthesis: a
// `ready` line, then for each {"type":"synthesize","id","text","voice",...options} its `chunk` lines (base64 of 16-bit
// little-endian mono samples at the model's rate) and one `end` or `error`. The options are speech.cpp's, by its names
// (src/options.cpp lists them); given as flags in kebab-case (--cfg-scale-text 4) they are the default of every
// request. The voice files are those `speech voice` writes. --precision chooses what the matrix products multiply
// (src/kernels.h); f32 by default. MODEL is a .gguf file or a model's name, fetched the first time (tools/models.h).
// Messages about the run go to stderr.

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

#include <poll.h>
#include <unistd.h>

#include "error.h"
#include "models.h"
#include "serve.h"
#include "json.h"
#include "options.h"
#include "synthesizer.h"
#include "wav.h"

namespace irodori {

namespace {

constexpr size_t kChunkSamples = 48000;

std::vector<int16_t> pcm16(const std::vector<float> & samples) {
    std::vector<int16_t> out(samples.size());
    for (size_t i = 0; i < samples.size(); i++) out[i] = (int16_t) std::lround(std::max(-1.0f, std::min(1.0f, samples[i])) * 32767.0f);
    return out;
}

MemoryMode parse_memory_mode(const std::string & name) {
    if (name == "resident") return MemoryMode::Resident;
    if (name == "balanced") return MemoryMode::Balanced;
    if (name == "low") return MemoryMode::Low;
    throw RequestError("invalid_argument", "--memory-mode takes resident, balanced or low", "memory_mode");
}

const char * memory_mode_name(MemoryMode m) {
    switch (m) {
        case MemoryMode::Resident: return "resident";
        case MemoryMode::Balanced: return "balanced";
        case MemoryMode::Low: return "low";
    }
    return "?";
}

/** The command line: the program's own flags, and the request options as text until the model says their types. */
struct CommandLine {
    std::string model, text, out, voice;
    std::map<std::string, std::string> voices;
    std::vector<std::pair<std::string, std::string>> flags;  // option name, its text ("" for a boolean alone)
    int threads = 0;
    int chunk_frames = 0;  // 0 decodes each sentence whole (opt-in)
    int idle_seconds = 0;  // 0 disables idle buffer release (opt-in)
    std::optional<MemoryMode> memory_mode;
    Precision precision = Precision::F32;
};

CommandLine parse(int argc, char ** argv) {
    if (argc < 3) throw std::runtime_error("usage: irodori-cpu worker|say MODEL [options]");
    CommandLine o;
    o.model = argv[2];
    for (int i = 3; i < argc; i++) {
        std::string a = argv[i], inline_value;
        bool has_inline = false;
        if (const size_t eq = a.find('='); a.rfind("--", 0) == 0 && eq != std::string::npos) {
            inline_value = a.substr(eq + 1);
            a = a.substr(0, eq);
            has_inline = true;
        }
        auto value = [&]() -> std::string {
            if (has_inline) return inline_value;
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "--add-voice") {
            const std::string v = value();
            const size_t eq = v.find('=');
            if (eq == std::string::npos || eq == 0) throw std::runtime_error("--add-voice takes NAME=FILE");
            o.voices[v.substr(0, eq)] = v.substr(eq + 1);
        } else if (a == "--codec-chunk-frames" && std::string(argv[1]) == "worker") {
            const std::string v = value();
            const char * end = v.data() + v.size();
            const auto parsed = std::from_chars(v.data(), end, o.chunk_frames);
            if (parsed.ec != std::errc{} || parsed.ptr != end || o.chunk_frames <= 0) {
                throw RequestError("invalid_argument", "--codec-chunk-frames needs a positive integer", "codec_chunk_frames");
            }
        } else if (a == "--idle-release-seconds" && std::string(argv[1]) == "worker") {
            const std::string v = value();
            const char * end = v.data() + v.size();
            const auto parsed = std::from_chars(v.data(), end, o.idle_seconds);
            if (parsed.ec != std::errc{} || parsed.ptr != end || o.idle_seconds < 0 ||
                o.idle_seconds > std::numeric_limits<int>::max() / 1000) {
                throw RequestError("invalid_argument", "--idle-release-seconds needs an integer from 0 to 2147483", "idle_release_seconds");
            }
        } else if (a == "--memory-mode") {
            o.memory_mode = parse_memory_mode(value());
        } else if (a == "--low-memory") {
            if (has_inline) {
                if (inline_value == "1" || inline_value == "true") o.memory_mode = MemoryMode::Low;
                else if (inline_value == "0" || inline_value == "false") o.memory_mode = MemoryMode::Resident;
                else throw RequestError("invalid_argument", "--low-memory takes true or false", "low_memory");
            } else {
                o.memory_mode = MemoryMode::Low;
            }
        } else if (a == "--threads") {
            o.threads = std::stoi(value());
        } else if (a == "--precision") {
            o.precision = parse_precision(value());
        } else if (a == "--text") {
            o.text = value();
        } else if (a == "-o") {
            o.out = value();
        } else if (a == "--voice" && std::string(argv[1]) == "say") {
            o.voice = value();
        } else if (a.rfind("--", 0) == 0) {
            std::string name = a.substr(2);
            std::replace(name.begin(), name.end(), '-', '_');
            // A boolean flag alone means true; whether it is a boolean is known once the model is read.
            const bool next_is_value = has_inline || (i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0);
            o.flags.push_back({name, next_is_value ? value() : ""});
        } else {
            throw std::runtime_error("unknown argument " + a);
        }
    }
    return o;
}

/** The flags as option values, each checked against the model, so that a wrong one stops the program before it serves. */
Values flag_values(const CommandLine & o, const Options & options) {
    Values values;
    for (const auto & [name, text] : o.flags) {
        if (!options.known(name)) throw std::runtime_error("no option --" + name);
        const JsonScalar v = text.empty() && options.boolean(name) ? JsonScalar(true) : options.parse(name, text);
        options.check(name, v);
        values[name] = v;
    }
    return values;
}

/** ,"stages":{"text":[seconds, multiply-adds],...}, for bench/'s shares of the peak. */
std::string stages_json(const StageCounts & s) {
    std::string out = ",\"stages\":{";
    for (int i = 0; i < kStages; i++) {
        char item[96];
        std::snprintf(item, sizeof item, "%s\"%s\":[%.4f,%.0f]", i ? "," : "", kStageNames[i], s.seconds[i], s.macs[i]);
        out += item;
    }
    return out + "}";
}

void say(const std::string & line) {
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

std::string error_line(const std::string & id, const std::string & code, const std::string & option, const std::string & message) {
    return "{\"type\":\"error\"" + (id.empty() ? std::string() : ",\"id\":" + json_string(id)) + ",\"error\":{\"code\":\"" + code +
           "\",\"option\":" + (option.empty() ? std::string("null") : json_string(option)) + ",\"message\":" + json_string(message) + "}}";
}

// Read one line from stdin without stdio buffering so poll() observes unread bytes accurately.
// When idle_seconds > 0, releases work buffers once stdin stays quiet for that interval.
bool read_request(std::string & pending, std::string & line, Synthesizer & synth, int idle_seconds) {
    int timeout = idle_seconds > 0 ? idle_seconds * 1000 : -1;
    line.clear();
    for (;;) {
        const size_t end = pending.find('\n');
        if (end != std::string::npos) {
            line.append(pending, 0, end);
            pending.erase(0, end + 1);
            return true;
        }
        line += pending;
        pending.clear();
        if (timeout >= 0) {
            pollfd input{STDIN_FILENO, POLLIN, 0};
            const int ready = poll(&input, 1, timeout);
            if (ready == 0) {
                synth.release_buffers();
                timeout = -1;
                continue;
            }
            if (ready < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("cannot wait for a request from stdin");
            }
        }
        char bytes[8192];
        const ssize_t n = read(STDIN_FILENO, bytes, sizeof bytes);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) throw std::runtime_error("cannot read a request from stdin");
        if (n == 0) return !line.empty();
        pending.assign(bytes, (size_t) n);
    }
}

int worker(const CommandLine & o, Synthesizer & synth, const Options & options, const Gguf & model) {
    const Values defaults = flag_values(o, options);
    std::map<std::string, Voice> voices;
    voices["none"] = Voice{};
    for (const auto & [name, path] : o.voices) voices[name] = synth.load_voice(path);
    synth.release_speaker_encoder();
    std::string names;
    for (const auto & [name, voice] : voices) names += (names.empty() ? "" : ",") + json_string(name);
    say("{\"type\":\"ready\",\"protocol\":4,\"defaults\":" + values_json(defaults) + ",\"model\":{\"name\":" + json_string(model.str("general.name")) +
        ",\"sample_rate\":" + std::to_string(synth.sample_rate()) + ",\"voices\":[" + names + "]}}");
    std::random_device device;
    std::string pending, line;
    while (read_request(pending, line, synth, o.idle_seconds)) {
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        std::string id;
        try {
            const auto request = parse_flat_object(line);
            const auto member = [&](const char * key) -> const JsonScalar * {
                const auto it = request.find(key);
                return it == request.end() || std::holds_alternative<std::nullptr_t>(it->second) ? nullptr : &it->second;
            };
            const JsonScalar * id_value = member("id");
            if (!id_value || !std::holds_alternative<std::string>(*id_value)) throw RequestError("invalid_argument", "a request needs a string id", "id");
            id = std::get<std::string>(*id_value);
            const JsonScalar * type = member("type");
            if (!type || !std::holds_alternative<std::string>(*type)) throw RequestError("invalid_argument", "a request needs a type", "type");
            const std::string kind = std::get<std::string>(*type);
            if (kind == "cancel") continue;
            if (kind != "synthesize") {
                throw RequestError("unsupported",
                                   kind == "chunk" ? "irodori-cpu does not continue preceding speech" : "this worker answers synthesize alone", "type");
            }
            const JsonScalar * text = member("text");
            if (!text || !std::holds_alternative<std::string>(*text)) throw RequestError("invalid_argument", "a synthesis needs a text", "text");
            Values values = defaults;
            for (const auto & [key, value] : request) {
                if (key != "type" && key != "id" && key != "text") values[key] = value;
            }
            const auto voice = values.find("voice");
            if (voice == values.end() || !std::holds_alternative<std::string>(voice->second)) {
                throw RequestError("invalid_argument", "a synthesis needs a voice: none or one added", "voice");
            }
            const auto found = voices.find(std::get<std::string>(voice->second));
            if (found == voices.end()) throw RequestError("invalid_argument", "no voice named " + std::get<std::string>(voice->second) + " was added", "voice");
            const uint64_t drawn = ((uint64_t) device() << 32 | device()) & ((1ull << 53) - 1);
            const Request r = options.request(std::get<std::string>(*text), values, drawn);
            size_t seq = 0, samples = 0;
            auto emit = [&](const std::vector<float> & audio) {
                const std::vector<int16_t> pcm = pcm16(audio);
                for (size_t at = 0; at < pcm.size(); at += kChunkSamples, seq++) {
                    const size_t n = std::min(kChunkSamples, pcm.size() - at);
                    say("{\"type\":\"chunk\",\"id\":" + json_string(id) + ",\"seq\":" + std::to_string(seq) + ",\"pcm\":\"" +
                        base64(reinterpret_cast<const uint8_t *>(pcm.data() + at), n * 2) + "\"}");
                }
                samples += pcm.size();
            };
            const Synthesizer::Result result = synth.synthesize(r, found->second, o.chunk_frames, emit);
            if (o.chunk_frames == 0) emit(result.samples);
            char times[160];
            std::snprintf(times, sizeof times, ",\"frames\":%d,\"text_seconds\":%.3f,\"sampling_seconds\":%.3f,\"codec_seconds\":%.3f", result.frames,
                          result.text_seconds, result.sampling_seconds, result.codec_seconds);
            say("{\"type\":\"end\",\"id\":" + json_string(id) + ",\"seed\":" + std::to_string(r.seed) + ",\"samples\":" + std::to_string(samples) +
                ",\"stop\":\"complete\"" + times + stages_json(result.stages) + "}");
        } catch (const RequestError & e) {
            say(error_line(id, e.code, e.option, e.what()));
        } catch (const std::exception & e) {
            say(error_line(id, "internal", "", e.what()));
        }
    }
    return 0;
}

int say_command(const CommandLine & o, Synthesizer & synth, const Options & options) {
    if (o.text.empty() || o.out.empty()) throw std::runtime_error("say needs --text and -o");
    const Voice voice = o.voice.empty() || o.voice == "none" ? Voice{} : synth.load_voice(o.voice);
    synth.release_speaker_encoder();
    const Request r = options.request(o.text, flag_values(o, options), 0);
    const Synthesizer::Result result = synth.synthesize(r, voice);
    write_wav(o.out, result.samples, synth.sample_rate());
    const double seconds = (double) result.samples.size() / synth.sample_rate();
    const double total = result.text_seconds + result.sampling_seconds + result.codec_seconds;
    std::fprintf(stderr, "%.2f s of speech, %d frames, %lld tokens: text %.3f s, sampling %.3f s, codec %.3f s, RTFx %.2f\n", seconds, result.frames,
                 (long long) result.tokens, result.text_seconds, result.sampling_seconds, result.codec_seconds, seconds / total);
    return 0;
}

}  // namespace

int serve(int argc, char ** argv) {
    const std::string command = argv[1];
    try {
        const CommandLine o = parse(argc, argv);
        MemoryMode mode = o.memory_mode.value_or(MemoryMode::Resident);
        if (!o.memory_mode) {
            if (const char * env = std::getenv("IRODORI_MEMORY_MODE"); env && *env) mode = parse_memory_mode(env);
        }
        if (mode == MemoryMode::Low) configure_low_memory_allocator();
        if (o.threads > 0) set_threads(o.threads);
        const char * why = nullptr;
        const Kernels kernels = select_kernels(o.precision, &why);
        std::fprintf(stderr, "kernels: %s (%s), %s, %d threads%s%s\n", kernels.name, why, precision_name(kernels.precision), threads(),
                     mode == MemoryMode::Resident ? "" : ", memory-mode=",
                     mode == MemoryMode::Resident ? "" : memory_mode_name(mode));
        const Gguf model(model_file(o.model));
        Synthesizer synth(model, kernels, mode);
        const Options options(model, synth);
        return command == "worker" ? worker(o, synth, options, model) : say_command(o, synth, options);
    } catch (const std::exception & e) {
        const RequestError * request = dynamic_cast<const RequestError *>(&e);
        if (command == "worker") {
            say("{\"type\":\"fatal\",\"error\":{\"code\":\"" + (request ? request->code : std::string("model_file")) + "\",\"option\":" +
                (request ? json_string(request->option) : std::string("null")) + ",\"message\":" + json_string(e.what()) + "}}");
        } else {
            std::fprintf(stderr, "error: %s\n", e.what());
        }
        return 1;
    }
}

}  // namespace irodori
