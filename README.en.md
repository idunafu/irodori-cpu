<p align="center"><img src="docs/images/banner.png" alt="irodori-cpu" width="768"></p>

<p align="center">
  A fast runtime for Irodori-TTS that runs on the CPU alone. It works on Muse too
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#on-muse">On Muse</a> ·
  <a href="#models">Models</a> ·
  <a href="#commands">Commands</a> ·
  <a href="#accuracy-and-speed">Accuracy and speed</a> ·
  <a href="#documentation">Documentation</a>
</p>

<p align="center">
  <a href="README.md">日本語</a> · English
</p>

<p align="center">
  <a href="https://github.com/nyosegawa/irodori-cpu/actions/workflows/build.yml"><img src="https://img.shields.io/github/actions/workflow/status/nyosegawa/irodori-cpu/build.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="https://github.com/nyosegawa/irodori-cpu/releases/latest"><img src="https://img.shields.io/github/v/release/nyosegawa/irodori-cpu?style=flat-square" alt="Latest release"></a>
  <img src="https://img.shields.io/badge/Linux-x64%20%C2%B7%20CPU-lightgrey?style=flat-square" alt="Linux x64, CPU">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-green?style=flat-square" alt="Apache License 2.0"></a>
</p>

irodori-cpu runs v5-Small and v5-Small-MF of [Irodori-TTS](https://github.com/Aratako/Irodori-TTS), a Japanese speech synthesis model, on computers without a GPU. It speaks in the voice of a recorded person, or in a voice and a way of speaking described in words.

- **Fast on the CPU alone.** On a 4-vCPU AMD EPYC, v5-Small-MF makes 11 seconds of speech a second. At `--precision f32` it still makes 3.6, about 9.5 times as fast as speech.cpp on the CPU.
- **One binary.** No Python and no CUDA. A model is fetched the first time it is used.
- **A stand-in for speech.cpp's worker.** It speaks the JSON Lines of `speech worker`, and shares its model files and voice files.
- **Checked against the official code.** Every stage, from the text's normalization to the audio, is compared with the official implementation.

One request makes up to 60 s of speech. A longer text is read a sentence at a time, joined with 0.3 s of silence. It does not continue preceding speech.

> To an agent: given this repository and asked to read text aloud or make a voice, read [skills/irodori-cpu/SKILL.md](skills/irodori-cpu/SKILL.md) and follow it.

## Install

On x86-64 or arm64 Linux (glibc 2.34 or later) or a Mac with Apple silicon (macOS 11 or later), this installs it as `~/.local/bin/irodori-cpu`. Linux arm64 and the Mac are supported from 0.2.0.

```sh
curl -fsSL https://raw.githubusercontent.com/nyosegawa/irodori-cpu/main/install.sh | sh
```

When a new release is out, `irodori-cpu update` installs it. Releases are signed, and `update` checks the signature before it replaces anything; when it does not hold, it stops and changes nothing. install.sh checks the same signature when the system has ssh-keygen. The keys' fingerprints are `SHA256:mfIC586dgdUuOLNQMfOnF/NOy8XO02q46goF0rZiaec` and `SHA256:PrBMLwe/C4OGxpxhO4sX1BF+S9xDHpIAVZ/Al79tFgI`. From 0.1.3 or earlier, run `update` once; the updates after it check the signature.

It runs on a CPU without AVX-512 too, several times slower. To build from source, run `cmake -B build && cmake --build build -j` with CMake and a C++17 compiler.

## Quick start

```sh
# Fetch the model (about 1.7 GB; say and the others fetch it too when given its name and it is missing)
irodori-cpu pull irodori-tts-v5-mf

# Make a voice file from a reference recording
irodori-cpu voice me.wav me.voice.gguf

# Speak in that voice; [笑い] is one of v5's tags
irodori-cpu say irodori-tts-v5-mf --voice me.voice.gguf --text "[笑い]明日の東京は晴れです。" -o out.wav

# Describe the voice and the way of speaking in words (v5-Small only)
irodori-cpu say irodori-tts-v5 --voice none --voice-caption "落ち着いた低い男性の声" \
  --instructions "ゆっくり話す" --text "明日の東京は晴れです。" -o out.wav
```

From a program, start `irodori-cpu worker`; [docs/worker.md](docs/worker.md) has its protocol.

By default it runs a thread for each physical core, and no more than a cgroup's CPU quota allows. Where the cap cannot be seen, as on Muse, fewer `--threads` run faster.

## On Muse

Give Muse's agent this repository's URL and what you want:

```text
Speak 「今日はいい天気ですね。」 with https://github.com/nyosegawa/irodori-cpu.
```

The agent installs irodori-cpu, speaks the text and gives you the file. The speech and voices it makes are kept in `/home/hatch/irodori/`, so a replaced VM does not lose them.

You can also ask for these. Start each request with this repository's URL.

- **Speak in your own voice.** Attach a WAVE recording of one person speaking for a few seconds to a few tens of seconds, and ask "keep the voice of this recording as 'my voice'". After that, ask "read this in 'my voice'".
- **Make a voice from words.** Ask "make a calm, low male voice", and the agent makes five candidates; listen and choose one. Making them takes a few minutes.
- **Read a long text.** Attach the text and ask "read this aloud".

Do not imitate another person's voice without their consent.

Muse's VM has 4 vCPUs, but only about 1.5 CPUs of them can be used. On a VM with an AMD EPYC 9D25 it made about 3.4 seconds of speech a second on 20 sentences, about 140 s of speech (0.1.8, v5-Small-MF, `int8`, 2 threads). A VM with another CPU may run about half as fast.

## Models

| Name | Model | Default steps | Voice caption | File (q8_0 / f16) |
|---|---|---|---|---|
| `irodori-tts-v5-mf` | [Aratako/Irodori-TTS-v5-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF) | 4 | no | 1.65 / 2.73 GB |
| `irodori-tts-v5` | [Aratako/Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) | 40 (guided) | yes | 1.66 / 2.75 GB |

Both take a reference's voice, `--voice none` (the model chooses the voice), instructions on the way of speaking (`--instructions`) and v5's tags.

- Use the faster v5-Small-MF unless you need more. Use v5-Small to make a voice from a voice caption, or to tune the steps and the guidance.
- To use a voice made with v5-Small on MF, make a voice file from speech v5-Small made in it.
- A name alone uses the Q8_0 file; `:f16`, as in `irodori-tts-v5-mf:f16`, uses the F16 one.
- The model files are kept in speech.cpp's folder, so speech.cpp can share them.

## Commands

| Command | What it does |
|---|---|
| `irodori-cpu say MODEL --text TEXT -o OUT.wav` | speaks a text into a WAVE file |
| `irodori-cpu worker MODEL` | answers JSON Lines on stdin (as speech.cpp's `speech worker` does) |
| `irodori-cpu serve MODEL [MODEL]` | serves OpenAI's speech API (`/v1/audio/speech`) over HTTP |
| `irodori-cpu voice REF.wav... OUT.voice.gguf` | makes a voice file from reference recordings |
| `irodori-cpu options MODEL [--json]` | lists the options a model takes, with their types, ranges and defaults |
| `irodori-cpu pull NAME[:TYPE]...` | fetches models and prints their paths |
| `irodori-cpu update [--check]` | updates to the latest release once its signature holds; `--check` only says whether one is out |

`say` and `worker` take speech.cpp's options by its names (`--steps`, `--seed`, `--speed` and others). [docs/options.md](docs/options.md) lists them (in Japanese).

## Accuracy and speed

`--precision` chooses the precision of the DiT's and the codec's matrix products. `int8`, the default, is the fastest and takes the least memory. `f32` gives the speech closest to the official implementation. Against `f32`, `int8` and `bf16` sound like another take of the same sentence, as easy to make out. Every precision runs with AVX2, FMA and F16C or with AVX-512F/BW/VL. `int8` runs several times faster on a CPU with AVX-VNNI or AVX512_VNNI, and on a Xeon with AMX under Linux, `int8` and `bf16` multiply on AMX.

Measured on a GCP c4d-highcpu-4 (AMD EPYC 9B45, 4 vCPU) with 20 sentences, about 150 s of speech (2026-12-16). Speed is given as seconds of speech made a second (RTFx).

| | `f32` | `bf16` | `int8` |
|---|---|---|---|
| v5-Small-MF, 4 steps, 4 threads | 3.55 | 6.45 | 11.0 |
| v5-Small, 40 steps, 4 threads | 0.404 | 0.739 | 1.31 |
| v5-Small, 16 steps, 4 threads | 0.919 | 1.68 | 2.96 |
| v5-Small-MF, capped at 1.5 CPUs, 2 threads | 2.61 | 4.70 | 7.73 |
| CER heard by qwen3-asr-1.7b, MF / v5-Small | 1.74% / 1.00% | 1.82% / 1.00% | 1.66% / 0.91% |
| Peak memory, MF | 1.7 GiB | 1.5 GiB | 0.9 GiB |

speech.cpp's worker on the same CPU made 0.374 with v5-Small-MF and 0.094 with v5-Small at 40 steps. [docs/accuracy.md](docs/accuracy.md) has the checks against the official implementation (in Japanese).

## Documentation

- [docs/options.md](docs/options.md): the commands' and the requests' options, and how to choose a precision
- [docs/worker.md](docs/worker.md): the worker's protocol
- [docs/serve.md](docs/serve.md): using it as OpenAI's speech API
- [docs/accuracy.md](docs/accuracy.md): the checks against the official implementation, and how speed is measured
- [AGENTS.md](AGENTS.md): the design and the measurements, for developers

## License

irodori-cpu's code is under the Apache License 2.0 ([LICENSE](LICENSE)).

The model files are the conversions [speech.cpp](https://github.com/nyosegawa/speech.cpp) put on Hugging Face. Each holds Aratako's [Irodori-TTS v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) or [v5-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF), the codec [Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim) and the text encoders. All are under the MIT License.

Irodori-TTS comes with ethical restrictions. Imitating a person's voice without their consent and making speech to mislead are forbidden. Read the model cards before use.
