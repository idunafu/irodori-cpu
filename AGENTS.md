# AGENTS.md

irodori-cpu runs Irodori-TTS v5-Small-MF (Aratako/Irodori-TTS-v5-Small-MF) at 4 steps and Irodori-TTS v5-Small
(Aratako/Irodori-TTS-v5-Small) at 40 guided steps on the CPU, as fast as a 4-vCPU x86 machine allows, so that either
model runs where there is no GPU. Its first target is the VM of Muse, where an agent runs it for the people who use
Muse. Earlier versions of the model are not read.

## What it is for

- Throughput, not latency: what counts is when a sentence, or the last of many, is done. Sentences are synthesized one
  after another, each in one pass and decoded whole; nothing streams.
- A voice is computed once: what the reference recording gives is kept in a voice file and reused for every sentence.
- A text with v5's tags (`[笑い]` and the scoped ones) in the voice of a reference, or without one (voice `none`), with
  the style caption (`instructions`) on both models and the voice caption (`voice_caption`, for voice `none`) on
  v5-Small, whose MF version was not trained with it and refuses it. v5-Small runs speech.cpp's guidance with the
  file's defaults: the text, tag, speaker, voice caption and style branches as rows of one DiT pass.
- Continuations of speech (`original_text`, a `chunk` request), the chaining of a long text and streaming are left
  out; a request for them gets the error `unsupported`.
- `--precision` chooses what the DiT's and the codec's matrix products multiply, once for a run: `f32` (the default)
  the file's weights as they are, summed in float32; `bf16` weights and each product's input rounded to BF16
  (vdpbf16ps); `int8` both as int8 with a scale for each row (a weight's output channel and tap, an input's frame),
  each row's products summed as integers (vpdpbusd) and converted once. The
  text, caption and speaker encoders and the duration predictor run f32 at every precision; the attention, norms and
  activations are float32 throughout.
- One binary runs both models and tells them apart by the file's keys (`irodori-tts.flow`,
  `irodori-tts.caption_condition`). It reads the F16 and Q8_0 GGUF files speech.cpp 0.16.0
  makes of them (`Irodori-TTS-1.3B-MF-v5-F16.gguf`, `Irodori-TTS-1.3B-v5-F16.gguf` and their Q8_0 files) with its own
  reader; nothing of ggml is linked. A Q8_0 file runs at every precision: int8 rounds its values again to a scale for
  each row, and f32 keeps them in half precision.
- It needs nothing of speech.cpp to run: `irodori-cpu pull` fetches those files from the repositories, revisions and
  SHA-256 that speech.cpp 3df264c's catalog pins (`tools/models.cpp`), into speech.cpp's model folder so that the two
  share them, and `irodori-cpu voice` makes voice files as `speech voice` does, the same file for the same latent.
  speech.cpp is run beside it only to compare outputs and speed.
- A program talks to it as it talks to `speech worker` (JSON Lines on stdin and stdout), so that a program written for
  speech.cpp's worker only chooses which process to start. Requests take speech.cpp's options by its names and are
  refused as speech.cpp refuses them, with its error codes (`invalid_argument`, `out_of_range`, `unsupported`) and the
  option named.

## Layout

- `src/gguf.*`: the GGUF reader (the file mapped, its keys and its F32, F16, Q8_0 and BF16 tensors).
- `src/kernels.h`: the interface every ISA's kernels fill, the precisions and the packed weight;
  `src/kernels/plain.cpp` the plain ones; `src/kernels/avx512-products.cpp` the AVX-512 matrix products of every
  format and the grouped linear layers, `src/kernels/avx512-codec.cpp` the codec's fused residual units and its
  single-channel conv_out, `src/kernels/avx512-products.h` what the two share, `src/kernels/avx512-pack.cpp` the
  packing of their weights and `src/kernels/avx512.cpp` the rest (the attention, the DiT's norms and RoPE, tanh);
  `src/kernels/sse41-products.cpp`, `src/kernels/sse41-pack.cpp` and `src/kernels/sse41.cpp` the SSE4.1 equivalents;
  `src/kernels/dispatch.cpp` the choice of a set for the CPU and the
  precision. `src/numeric.h`: the rounding to half precision and BF16 and the int8 quantization that every set shares,
  so that the plain kernels multiply the same values.
- `src/stages.*`: each request stage's time and multiply-adds, which the worker's `end` line gives.
- `src/codec.*`: the codec's decoder, a sentence's latent to its samples at once.
- `src/dit.*`: the DiT: a sentence's condition keys and values once (`prepare`), the time condition and its AdaLN
  modulation once per time, and the velocity of a step for each guided branch, the branches as rows of one pass.
- `src/sampler.*`: the steps: MeanFlow, or the rectified flow with speech.cpp's guidance (its branches, scales, time
  ranges, schedule, rescale, truncation and speaker noise), and the noise of a seed.
- `src/linear.*`: linear layers packed once for the kernels at a precision, and the small shared operations.
- `src/parallel.*`: `parallel_for`, on threads kept for the run, which sleep between calls.
- `src/text-normalizer.*` (v5's normalization, its tags kept as written), `src/unicode.*` (NFKC of Unicode 15.0, as
  Python 3.12 has it; `src/unicode-data.inc` is generated by `tools/unicode-data.py`), `src/tokenizer.*` (Unigram) and
  `src/text-encoder.*` (the two ModernBERTs and their projectors): a sentence, its voice caption and its style caption
  to their states.
- `src/speaker.*`: a reference's latent to the speaker condition. `src/duration.*`: each token's frames, tags, spans
  and captions included, and the sentence's length, predicted or fixed.
- `src/options.*`: speech.cpp's request options, which of them a model takes, their ranges and the request they make;
  `src/error.h` the error a request is refused with.
- `src/synthesizer.*`: a sentence to its samples: voice files, noise, the sampler, the tail cut and the codec, which
  decodes only up to its reach past the cut.
- `src/codec.*`'s other half, `src/encoder.*`: the codec's encoder to its posterior mean, a reference to its latent, on
  the kernels in f32. `src/wav.*`, `src/resample.*` (speech.cpp's kaiser_best resampling) and `src/loudness.*`
  (BS.1770 as audiotools measures it) bring a recording to it, and `src/voice-file.*` writes the voice file as ggml's
  GGUF writer does.
- `tools/`: the command `irodori-cpu`. `main.cpp` dispatches; `serve.cpp` is `worker`, which answers JSON Lines as
  speech.cpp's `speech worker` does for synthesis, and `say`, which writes a WAV file; `models.cpp` the two models'
  files, the model folder and `pull`, which runs the system's curl (`process.cpp`) and checks SHA-256 (`sha256.cpp`,
  speech.cpp's); `voice.cpp` the voice command; `update.cpp` `update`, which finds the latest release and installs it
  with `release.cpp`: SHA256SUMS's SSH signature (`signature.cpp`, P-256 in `p256.cpp`, `sha512.cpp`) checked against
  the keys of `release-keys.pub`, compiled in through `release-keys.h.in`, then the archive's SHA-256, its binary's
  version and the link renamed into place, nothing changed if a check fails. The version is CMakeLists.txt's, through
  `version.h.in`.
- `install.sh`: speech.cpp's installer for this program: a release from github.com into
  `~/.local/share/irodori-cpu/<version>/`, linked from `~/.local/bin`, its signature checked with ssh-keygen where the
  system has it, against `release_keys`, the lines of `tools/release-keys.pub`.
- `.github/workflows/build.yml`: every push builds the Linux x64 archive on ubuntu-22.04 with its GCC 11 (libstdc++ and
  libgcc linked in, glibc 2.34 or later; built with GCC 13 from the Ubuntu toolchain PPA, the binary needed glibc 2.35
  (2026-12-15), so the release skill times the draft's own binary instead), runs `kernels-check`, `signature-check` and
  `update-check`, and checks what the binary needs and that install.sh's keys are `tools/release-keys.pub`'s; a tag
  `v<version>` that matches CMakeLists.txt's version attests the archive and makes it and SHA256SUMS a draft release,
  which the maintainer signs and publishes (`release` skill).
- `README.md` (Japanese, the default) and `README.en.md` (English) say the same; `docs/` (Japanese) holds what the
  README points to: `options.md`, `worker.md` and `accuracy.md`.
- `tests/`: checks against the official implementation, on the dumps that speech.cpp's
  `reference/irodori-tts-v5/dump.py` writes (each stage's input and output, the request's options in `meta.json`) and
  the cases of its `text_cases.py`: `codec-check`, `dit-check`, `text-check`, `voice-check`, `synthesis-check` and
  `encoder-check` (the loudness and the encoder against a reference's dumps), each
  `<model.gguf> <dump dir>...`, with the plain kernels under `IRODORI_KERNELS=plain` and at a precision under
  `IRODORI_PRECISION=bf16` or `int8`; `tests/meta.h` reads a dump's `meta.json` and `tests/bounds.h` holds each
  precision's bounds. `kernels-check` compares the CPU's kernels with the plain ones at every precision and weight type.
  `signature-check` and `update-check` check what `update` checks a release with, on `tests/data/signature`, which
  `tests/make-signature-data.py` writes: Wycheproof's P-256 vectors, OpenSSL's verdicts, SHA-512 digests, SSH
  signatures of throwaway keys and fake releases.
- `tools/gguf-dump`: a GGUF file's keys and tensors.
- `skills/`: the agent skills; `.claude/skills` and `.agents/skills` link to it.
- `bench/`: measurements: `speechcpp-baseline.sh` (speech.cpp's worker on v5-Small-MF), `small-runs.sh` (v5-Small
  against speech.cpp's worker, and v5-Small-MF again), `muse-worker.sh` (this worker on Muse's VM),
  `worker-bench.py` (a worker given one request after another, summing its stages), `timed.py` (wall time, peak memory and
  steal), `peak.cpp` (the host's FMA, vdpbf16ps, vpdpbusd and memory peaks), `share.py` (each stage's share of them),
  `cer.py` (the CER of a worker's speech on speech-bench's sentences, heard by qwen3-asr-1.7b), `precision-runs.sh`
  (every precision's speed, memory and CER, at length), `readme-numbers.py` (the README's table in minutes: v5-Small's
  40 and 16 steps computed from a run of 8, the CER only when asked), `load-probe.py` (the disk's read speed and a worker's load and first
  requests from a dropped page cache, a prefetched one and a warm one), `release-runs.py` (published releases'
  workers on the same sentences, in turn), `stage-profile.cpp` (each operation's and shape's time in a warm DiT step
  or decoder pass) and `attention.cpp` (the DiT's attention alone).

Build with `cmake -B build && cmake --build build -j`.

## Machines

- Every kernel is written here in plain C++ (running on any CPU and serving as the reference in tests), in x86
  AVX-512F/BW/VL + VNNI + BF16 (the set both of Muse's hosts have), and in x86 SSE4.1 (no AVX, FMA or F16C).
  VBMI, VP2INTERSECT and AMX are not used.
- The kernels of each ISA live in a folder of their own behind one interface; another ISA is another folder.
- At start the CPU is read with cpuid, the kernels are chosen, and the choice is logged. A CPU without the x86 set runs
  the plain kernels, and says so.

### Muse's VM (measured 2026-11-02 to 2026-12-13)

- KVM (cloud-hypervisor) with a systemd-nspawn container, Ubuntu 24.04, 4 vCPU, 7.8 GiB, no GPU.
- The host changes when the VM is replaced: AMD EPYC 9D25 (Zen 5) or Intel Xeon Platinum 8321HC (Cooper Lake,
  1.40 GHz, L3 35.8 MiB); speech synthesis ran about 2.4 times faster on the EPYC.
- The container gets about 1.5 CPUs whatever `nproc` says: four processes counting at once did 1.4 times the work of
  one, and `/sys/fs/cgroup/cpu.max` cannot be read there. Threads past the quota wait for each other at every step of
  the work, so the worker runs fastest there with `--threads 2`.
- On the EPYC one thread ran at about half the speed of one on the development machine under `CPUQuota=150%`, in
  speech.cpp and in this runtime alike; its 4 vCPUs share 2 L1 and L2 caches.
- One process got 5,888 MiB before the OOM killer stopped it, with swap unused; plan for 5.5 GiB in all processes.
- Only `/home/hatch` (150 GB) survives a replacement; `/tmp` and running processes do not, so a run writes each sentence
  there and continues from them when started again.
- Measured by an agent on Muse (2026-12-12, irodori-cpu 0.1.0, the host and the options not recorded, short sentences
  of about 1.9 s): one `say` of v5-Small-MF took 16.5 s, about 14 s of it loading; a worker was ready
  in 5.2 s, and in 7.2 s on a VM just replaced. v5-Small-MF ran at RTFx 0.82 in the voice `none` (the first request's
  text stage 0.83 s) and 1.18 with a voice file; v5-Small with a voice caption at 0.16, 4.2 s of it the text stage,
  which packs the caption encoder on the first caption.
- Measured again by an agent on Muse with 0.1.1 (2026-12-12, AMD EPYC 9D25, booted 16:24:56, `--threads 2 --precision
  int8`, the same 1.92 s sentence, one run after another): three `say` took 9.13, 3.91 and 3.52 s, their loads (the
  wall time less the stages) 6.2, 2.4 and 2.1 s; the first, from disk, also spent 1.27 s in the text stage where the
  others spent 0.06. A worker was then ready in 2.87 and 1.61 s. Against 0.1.0's warm 5.2 s, the warm load is 3.2
  times faster, as packing is on the development machine; from disk it is still about 6 s. RTFx 1.25 to 1.31 warm.
- A long text, measured by an agent on Muse with 0.1.1 and the bench of 9f0f631 (2026-12-12, AMD EPYC 9D25, booted
  23:56:13 just before, steal under 1%): `bench/worker-bench.py` under `bench/timed.py` on the 20 sentences of
  `speechcpp-baseline.sh` (152.0 s of speech), v5-Small-MF's Q8_0 file, in a voice file made from irodori-cpu's own
  `say --voice none --seed 3`, one run after another in the order below. The stages are seconds summed over the
  sentences.

  | Run | RTFx | Load | Peak memory | Text | Sampling | Codec |
  |---|---|---|---|---|---|---|
  | int8, 2 threads | 1.112 | 6.3 s | 2.37 GiB | 4.48 s | 34.06 s | 96.88 s (71%) |
  | f32, 2 threads | 0.664 | 5.3 s | 2.73 GiB | 3.50 s | 67.26 s | 156.40 s (68%) |
  | int8, 1 thread | 0.918 | 7.7 s | 2.37 GiB | 2.90 s | 44.34 s | 117.55 s (71%) |
  | int8, 2 threads again | 1.183 | 5.9 s | 2.37 GiB | 2.77 s | 32.88 s | 91.80 s (72%) |

  Two threads run 1.2 to 1.3 times as fast as one. Against the development machine under `CPUQuota=150%` with 2
  threads (3.25 at int8, 1.68 at f32, above), Muse runs at 0.35 of its speed at int8 and 0.40 at f32: the codec, whose
  work outside the products takes the same time at every precision, is 71% of the time at int8, so int8 gains less
  here. These runs predate the codec's buffers being reused (Codec, below).
- The same runs with 0.1.2 and the bench of its tag, 28df146 (2026-12-13, AMD EPYC 9D25, booted 11:48:08, steal under
  1%, the same sentences and voice file, the VM not replaced between runs):

  | Run | RTFx | Load | Peak memory | Text | Sampling | Codec |
  |---|---|---|---|---|---|---|
  | int8, 2 threads | 1.846 | 6.2 s | 2.12 GiB | 3.48 s | 27.61 s | 50.42 s (61%) |
  | f32, 2 threads | 0.834 | 6.2 s | 2.47 GiB | 2.30 s | 61.94 s | 117.01 s (64%) |
  | int8, 1 thread | 1.378 | 5.8 s | 2.13 GiB | 2.86 s | 37.11 s | 69.55 s (63%) |
  | int8, 2 threads again | 1.987 | 3.4 s | 2.13 GiB | 1.91 s | 25.88 s | 48.07 s (63%) |

  Against 0.1.1, int8 on 2 threads is 1.66 to 1.68 times as fast (the codec 1.9 times, the sampling 1.2 to 1.3), f32
  1.26 times and int8 on 1 thread 1.50 times; 2 threads run 1.34 to 1.44 times as fast as one. Against the development
  machine under `CPUQuota=150%` with 2 threads on 0308039 (4.38 at int8, 1.93 at f32, Precision below), Muse runs at
  0.42 to 0.45 of its speed at int8 and 0.43 at f32, where 0.1.1 ran at 0.35 and 0.40: the codec's work outside the
  products, which kept int8 from gaining on Muse, is what 0.1.2 cut most.
- A probe by an agent on Muse (2026-12-13, AMD EPYC 9D25, booted 13:27:33, a VM other than the one above, v0.1.2's
  checkout). Each vCPU is a core of its own to Linux (no SMT siblings), but vCPUs 0 and 1 share their L1 and L2 caches
  (1 MiB) and all four share 32 MiB of L3. `/proc/self/cgroup` is `0::/`; `cpu.stat` has no throttling counters, so
  the 1.5 CPUs are not a cgroup quota of the container. perf is not installed and `perf_event_paranoid` is 4, so
  profiling stays on the development machine. `bench/peak.cpp`:

  | Threads | FMA f32 | vdpbf16ps | vpdpbusd | Memory read |
  |---|---|---|---|---|
  | 1 | 114 GFLOPS | 203 GFLOPS | 466 G ops/s | 17.0 GB/s |
  | 2 | 125 GFLOPS | 322 GFLOPS | 690 G ops/s | 21.2 GB/s |
  | 4 | 173 GFLOPS | 316 GFLOPS | 606 G ops/s | 19.7 GB/s |

  One thread has 0.43 of the development machine's FMA on one thread (263), about 0.4 of its vdpbf16ps and vpdpbusd on
  one core (half of its 4-thread peaks) and 0.34 of its memory bandwidth (50 GB/s). The int8 worker spends 63% of its
  time in the codec on Muse and 64% under `CPUQuota=150%` on the development machine (0308039: 22.03 of 34.4 s), so Muse is
  that machine scaled down, with no stage of its own to work on. The worker at int8 on 2 threads pinned with
  `taskset` to vCPUs 0 and 1 (sharing L2) or 0 and 2 (sharing L3 only), alternately with no pinning, 2 rounds: 75.7 to
  77.7 s of synthesis warm, the placements within 1% of each other, so pinning gains nothing. The first, cold run took
  89.8 s (load 6.5 s, text 4.20 s).
- The long text again with 0.1.3 and the bench of its tag, 7ee286b (2026-12-13, AMD EPYC 9D25, booted 17:18:00, the
  first run 11 minutes after, steal under 0.6%, the same sentences and voice file, the VM not replaced between runs):

  | Run | RTFx | Load | Peak memory | Text | Sampling | Codec |
  |---|---|---|---|---|---|---|
  | int8, 2 threads | 2.160 | 6.4 s | 1.82 GiB | 4.14 s | 22.50 s | 42.52 s (60%) |
  | f32, 2 threads | 0.891 | 5.4 s | 2.52 GiB | 1.83 s | 58.81 s | 108.95 s (64%) |
  | int8, 1 thread | 1.732 | 1.5 s | 1.99 GiB | 2.51 s | 31.03 s | 53.57 s (61%) |
  | int8, 2 threads again | 2.471 | 1.5 s | 1.99 GiB | 1.92 s | 21.66 s | 37.37 s (61%) |

  Against 0.1.2, int8 on 2 threads is 1.17 to 1.24 times as fast, f32 1.07 times and int8 on 1 thread 1.26 times; 2
  threads run 1.25 to 1.43 times as fast as one. Against the development machine under `CPUQuota=150%` with 2 threads
  on 9062993 (5.51 at int8, 2.00 at f32), Muse runs at 0.39 to 0.45 of its speed at int8 and 0.45 at f32, as with
  0.1.2. The first run, its file read from disk, was 13% slower than the last in its codec too (42.52 against 37.37
  s), not only in its load and text stage. One short `say` with 2 threads at int8 (2.20 s of speech, its stages 1.05
  and 1.14 s) then took 2.32 and 2.49 s, so about 1.3 s of loading warm, where 0.1.1's took 2.1 to 2.4 s.
- The VM reaches the network through an egress proxy its environment names (`https_proxy=http://hatch-egress-proxy:3128`
  and `CURL_CA_BUNDLE=/run/hatch/egress-tls/ca-bundle.pem`, a CA of its own); a command run under `env -i` loses them,
  and curl then fails with `wrong version number` (2026-12-14). Commands run as root there, so GNU tar gives unpacked
  files the archive's owner (CI's uid 1001) unless told `--no-same-owner`, and chown to it is refused under
  /home/hatch and, at times, elsewhere: install.sh's tar failed, and its mv from /tmp warned that it could not keep
  the owner. install.sh now unpacks beside the installed versions with `--no-same-owner`, as update does; 0.1.3's
  update to 0.1.4 then ran there without a warning, the signature checked (2026-12-14, booted 03:35:17).
- `bench/load-probe.py` of 40ac3e5 by an agent on Muse (2026-12-14, AMD EPYC 9D25, booted 15:38:01, 0.1.4, `--threads
  2 --precision int8`, v5-Small-MF's Q8_0 file, 3 rounds, steal 0.5%). HOME is /home/hatch, so the model folder is
  `/home/hatch/.cache/speech.cpp/models`, on btrfs over `/dev/mapper/rv` with `compress-force=zstd:3`; the root is an
  overlay whose upper folder is under /run. MemAvailable was 356 MiB when the probe started. The file read with pread
  at 182, 165 and 137 MB/s (1 thread of 1 MiB, 1 of 8 MiB, 4 of 1 MiB), then at 52 to 55 MB/s in every way, 16
  threads and a page at a time through a mapping included, for the remaining 7 reads (about 30 s each): the disk
  gives a burst and then about 55 MB/s, and more threads do not read faster. A worker from a dropped cache was ready in
  21.4, 12.9 and 13.0 s, reading 1,138, 1,056 and 1,061 MB with 3.1 to 3.7 s of CPU, so it waits on the disk; the
  earlier loads from disk of about 6 s match the burst. The load reads what it packs: the DiT, the text encoder
  without its embeddings, the codec's decoder, the speaker encoder and the duration predictor, about 1.04 GB of the
  file's 1.65 GB (the caption encoder, the codec's encoder and the `prefix.` tensors, which nothing reads, stay on
  disk). The first request after the first cold load spent 2.17 s in the text stage, reading 115 MB in 36 major faults,
  about 3 MB read around each embedding row of 816 bytes; after the other two, 0.05 s and 4 MB. Started right after a
  run, the file was only 49 to 72% in the page cache, so a warm worker read 0.1 to 259 MB again and was ready in 1.23
  to 2.46 s. A prefetch of the whole file by 16 threads took 27.8 s and gained nothing. The requests (2.36, 4.92 and
  2.36 s of speech) took 0.9 to 1.2, 2.1 to 2.3 and 0.9 to 1.0 s whatever the cache.
- What holds the memory, asked of an agent on Muse (2026-12-14, booted 17:09:51, another VM): `/proc/meminfo` gave
  `Balloon: 6443824 kB`, so the hypervisor's balloon held 6.1 GiB of the 7.8 GiB, and MemAvailable was 399 MiB with
  no process but the agent's own (`hatch`, 336 MB) running; swap (1 GiB, zswap) held 96 MB. No tmpfs held more than
  9.6 MB. The balloon gives memory back when a process asks for it (a process got 5,888 MiB, above), but the page
  cache is what it takes, so the model file does not stay cached between runs. The file read at 180 MB/s with `dd`
  from a dropped cache, and again at 181 MB/s after 5 idle minutes, so the 55 MB/s above came after several GB read
  within minutes.
- `bench/release-runs.py` of 840d149 by an agent on Muse (2026-12-14, AMD EPYC 9D25, booted 18:20:42, `--threads 2
  --precision int8`, v5-Small-MF's Q8_0 file, the 20 sentences (144.6 s of speech) in a voice file of 0.1.5's own
  `say --voice none --seed 3`, 2 rounds, steal 0.5 to 0.9%): RTFx and the synthesis's seconds of each round.

  | Release | RTFx | Synthesis | Sampling | Codec |
  |---|---|---|---|---|
  | 0.1.1 | 1.187, 1.178 | 121.8, 122.7 s | 31.12 s | 87.40 s |
  | 0.1.2 | 1.940, 1.831 | 74.5, 79.0 s | 25.42 s | 47.53 s |
  | 0.1.3 | 2.423, 2.363 | 59.7, 61.2 s | 21.25 s | 36.42 s |
  | 0.1.5 | 2.344, 2.385 | 61.7, 60.6 s | 21.32 s | 36.90 s |

  0.1.5 runs 2.0 times as fast as 0.1.1 on the same VM, and as 0.1.3 does, as nothing between them changed the
  computation. One `say` of 0.1.5 with a sentence of 6.80 s of speech (its stages 3.3 s) then took 8.42, 8.46 and 6.26
  s from the command to the WAV file, the load included.
- `bench/release-runs.py` of v0.1.6 by an agent on Muse (2026-12-15, AMD EPYC 9D25, booted 03:54:50, `--threads 2
  --precision int8`, 142.5 s of speech, 2 rounds, steal under 1.1%, MemAvailable 819 MiB, Balloon 5.7 GiB): 0.1.5 at
  RTFx 2.293 and 2.108, 0.1.6 at 1.363 and 1.344 (sampling 21.0 to 32.9 s, codec 39.3 to 69.6 s), the peak memory
  1,829 to 1,383 MiB. The development machine gave the same with the two release archives (7.25 and 4.33 on two cores,
  `taskset -c 0,1`), where its own build of 0.1.6 ran at 8.8: CI builds with GCC 11, on which the inline asm of
  vpdpbusd kept the int8 tile's 24 accumulators on the stack, and every int8 product ran at 0.44 of the speed. With the
  intrinsic, GCC 11 built as CI does ran at 8.76 at int8 (0.1.5's release 7.25) and 2.82 at f32 (2.63), the audio the
  same byte for byte. Neither SMT siblings (`taskset -c 0,2`: 0.1.5 at 4.09, 0.1.6's own build at 4.83) nor the page
  cache dropped every 0.5 s (no change) slowed 0.1.6 more than 0.1.5.
- `bench/release-runs.py` of v0.1.7 by an agent on Muse (2026-12-15, AMD EPYC 9D25, booted 04:41:38, `--threads 2
  --precision int8`, 142.5 s of speech, 2 rounds, steal under 0.7%, MemAvailable 1,689 MiB, Balloon 4.8 GiB): 0.1.5 at
  RTFx 2.392 and 2.391, 0.1.7 at 2.900 and 2.841, 1.20 times as fast (sampling 20.65 to 15.73 s, codec 35.97 to 31.56
  s), the peak memory 1,949 to 2,029 MiB against 1,384. One `say` of 0.1.7 (2.16 s of speech) took 5.56, 1.58 and 1.57
  s, where 0.1.6's had taken about 2.6 s warm. Its first `update`, a few minutes after 0.1.7 was published, said 0.1.6
  was the latest release while github.com's releases/latest already pointed at 0.1.7; run again minutes later, it
  installed 0.1.7, the signature checked.
- Not yet confirmed: once the agent ends its turn, a process left running in the background (`nohup ... &`) stops
  within minutes, and the next turn may run on another VM. One `say` ends within the turn; a worker kept for later
  turns may not live to them.

### The development machine

A GCP `c4d-highcpu-4` (AMD EPYC 9B45, Zen 5, 2 cores with SMT, 6.9 GB). Stop it when it is not in use. CPUs 0 and 2
are the SMT threads of one core and 1 and 3 of the other (`lscpu -e`), so a run pinned to two cores uses `taskset -c
0,1`; pinned to 0 and 2, two threads of the decoder ran its products at half the speed a thread gets alone.

## Measuring

The commits named below are of the history before the first public commit, which was not published.

- Speed is reported as a share of the host's own peak, measured in the same run: FMA throughput in BF16 for matrix
  products, memory bandwidth for the rest. RTFx alone cannot tell a better kernel from a better host.
- A change and its baseline run alternately in one run, and the median of each is compared. Results from different VMs
  are not compared by their absolute values.
- Every result records the commit, the CPU's model and flags, the kernel, the boot time, the peak resident memory and
  the steal time from `/proc/stat`.
- Correctness: the same noise through this runtime and through the official implementation on the CPU in F32, compared
  by SNR.

### Correctness

The checks on the development machine with the AVX-512 kernels (2026-12-11, irodori-cpu e84b75c), on dumps of
speech.cpp's `dump.py` with seed 0 and the cases of `text_cases.py` (72 texts, 16 captions). v5-Small: noref-short,
voice-caption (voice none with a voice and a style caption), ref-tags (a reference and tags), alternating, noise-kv
(speaker noise and key and value scaling), fixed-seconds and full-steps, at 8 steps but full-steps at 40. v5-Small-MF:
mf-ref-tags, mf-style-noref, mf-noref-short and mf-steps-8 (8 steps), and mf-hai, mf-weather, mf-long and mf-hai-noref,
at 4 steps. On 7cc4c2b the plain kernels on an Apple M5 gave the same within 0.1 dB on v5-Small-MF:

| Stage | v5-Small | v5-Small-MF |
|---|---|---|
| Normalized text and ids, with and without tags, and the captions' ids | equal in every case and dump | equal in every case and dump |
| Text state | 66.8 to 73.8 dB | 72.3 to 74.0 dB |
| Text without tags, for the tag branch | 70.3 to 73.4 dB | (not guided) |
| Voice caption state | 69.7 to 74.7 dB | (not taken) |
| Style caption state | 71.6 to 76.8 dB | 76.8 dB |
| Speaker condition | 37.1 dB | 37.1 dB |
| Each token's frames | 56.6 to 89.6 dB | 53.3 to 89.4 dB |
| Length | the official frames | the official frames, but 611 for its 610 on mf-long |
| DiT output of each guided branch, each step | 57.2 to 74.8 dB | (one branch) |
| Velocity, each step from the official latent | 49.7 to 68.1 dB | 57.0 to 69.9 dB |
| Latent after every step from the official noise | 19.5 (ref-tags) to 55.5 dB | 47.4 to 61.0 dB |
| Codec | 114.6 to 117.4 dB | 114.6 to 117.4 dB |
| Whole synthesis from the official noise, speaker condition and length | 12.0 (ref-tags) to 50.0 dB | 21.3 to 54.4 dB |
| Encoder, mf-hai's reference to its latent (loudness 120.7 dB) | the same codec | 96.3 dB (99.2 with the plain kernels) |

The file's weights are in half precision. The official speaker encoder with its weights rounded so gives 35.3 dB on
mf-hai, one patch of the reference at 17 dB, so the speaker condition is as close as the file allows, and it moves the
predicted length by about a tenth of a frame. Guidance multiplies the difference of its branches by its scales (5 for
the speaker and the tags), so the rounding grows over the steps: from our own speaker condition the whole synthesis
gives 9.8 dB on ref-tags and 8.5 dB on noise-kv, and speech.cpp reports 13 to 49 dB for its F16 file on Vulkan. A wrong
operation falls to a few dB at the step where it acts.

### Speed

`bench/speechcpp-baseline.sh` and the worker on the development machine (2026-12-11, booted 06:01, irodori-cpu
7cc4c2b, the 20 fixed sentences of the baseline script (written by an LLM, CC0), 151.9 s of speech, a voice file of
`speech voice`, the F16 file):

| Run | RTFx | Peak memory |
|---|---|---|
| speech.cpp 3df264c, `-march=native`, its worker on the CPU, 4 steps | 0.374 | 2.83 GiB |
| irodori-cpu, 4 threads, 4 steps | 2.20 | 3.02 GiB |
| irodori-cpu, 4 threads, 8 steps | 1.70 | 3.02 GiB |
| irodori-cpu under `CPUQuota=150%`, 1 thread, 4 steps | 1.16 | 3.02 GiB |
| irodori-cpu under `CPUQuota=150%`, 2 threads, 4 steps | 1.72 | 3.02 GiB |
| irodori-cpu under `CPUQuota=150%`, 4 threads, 4 steps | 0.99 | 3.02 GiB |

The worker loads in 0.8 s; steal was 0%. The DiT takes about 0.038 s per step per second of speech (0.936 s a step for
24.4 s on mf-long) and the codec 0.27 to 0.31 s per second of speech, so at 4 steps the codec takes two thirds of the
time.

`bench/small-runs.sh` on the same machine, sentences and voice file (2026-12-11, booted 10:23, steal 0%). The speeds
are of irodori-cpu e84b75c. The peak memory is of 283cf7b, which packs the captions' encoder only when a request has a
caption; e84b75c packed it at load and peaked at 4.04 GiB on v5-Small, and its 16-step and MF runs gave the same RTFx
again on 283cf7b. v5-Small runs its guidance with the file's defaults: three branches a step (the conditioned one, one
without the text and one without the speaker) for a text without tags in the voice of a reference.

| Run | RTFx | Peak memory |
|---|---|---|
| speech.cpp 3df264c, its worker on the CPU, v5-Small, 40 steps | 0.094 | 2.93 GiB |
| irodori-cpu, v5-Small, 4 threads, 40 steps | 0.345 | |
| irodori-cpu, v5-Small, 4 threads, 16 steps | 0.742 | 3.15 GiB |
| irodori-cpu under `CPUQuota=150%`, v5-Small, 2 threads, 40 steps | 0.250 | |
| irodori-cpu under `CPUQuota=150%`, v5-Small, 2 threads, 16 steps | 0.545 | |
| irodori-cpu, v5-Small-MF, 4 threads, 4 steps | 2.22 | 3.12 GiB |

At 40 steps irodori-cpu is 3.7 times speech.cpp's speed. The steps and threads did not change the peak memory on
e84b75c (4.04 GiB in every v5-Small run), and a worker on 283cf7b answering requests with voice and style captions
peaked at 3.15 GiB too. v5-Small's DiT takes about 0.065 s per step per second of speech with three branches (0.345 s
a step for 5.32 s on full-steps), so at 40 steps it takes nine tenths of the time.

### Share of the peak

`bench/peak.cpp` on the development machine (2026-12-11, irodori-cpu ad4ed82): on 4 threads the float32 FMA peaks at
526 GFLOPS (263 on one thread, so the two cores' SMT threads share them), vdpbf16ps at 1,056 GFLOPS and vpdpbusd at
2,111 G integer operations a second (an operation is half a multiply-add, as for FMA); memory reads 50 GB/s from 1 to 4
threads. The worker's stages on the 20 sentences and the voice file, 4 threads, the F16 files, against the float32 FMA
peak (the multiply-adds of the matrix products and the attention; the element-wise work is not counted but takes its
time):

| Stage | v5-Small-MF, 4 steps: time | GFLOPS | Share | v5-Small, 40 steps: time | GFLOPS | Share |
|---|---|---|---|---|---|---|
| Text and captions | 0.92 s (1.4%) | 186 | 35% | 0.91 s (0.2%) | 187 | 36% |
| Duration | 0.05 s (0.1%) | 156 | 30% | 0.05 s (0.0%) | 157 | 30% |
| The DiT's conditions (prepare) | 0.26 s (0.4%) | 378 | 72% | 0.26 s (0.1%) | 375 | 71% |
| Sampling | 19.7 s (29.7%) | 430 | 82% | 378.8 s (89.0%) | 446 | 85% |
| Codec | 45.3 s (68.4%) | 367 | 70% | 45.4 s (10.7%) | 367 | 70% |

RTFx 2.29 and 0.357 in this run. The sampling's and the codec's products run at 70 to 85% of the float32 peak, so a
faster float32 kernel has little left to take; the rest of the codec's time went to its buffers and its snakes (Codec,
below). Short sentences
keep the text encoder's products small, at a third of the peak. What remains is a cheaper multiply-add:
`--precision bf16` and `int8`.

### Precision

What `--precision` does to the speech, its speed and its memory, on the development machine (2026-12-11, booted
12:15, irodori-cpu 73ce4b6, steal 0%). f32 and bf16 read the F16 files, int8 the Q8_0 ones speech.cpp fetches by
default; int8 on the F16 files gave the same checks within a few dB.

The checks against the official dumps above (AVX-512; `tests/bounds.h` holds each precision's bounds and why):

| Stage | f32, F16 file | bf16, F16 file | int8, Q8_0 file | f32, Q8_0 file |
|---|---|---|---|---|
| Text and caption states | 66.8 to 76.8 dB | the same (f32) | 38.7 to 48.4 dB | 38.7 to 48.4 dB |
| Speaker condition | 37.1 dB | the same (f32) | 26.9 dB | 26.9 dB |
| Length | the official, or one frame off | the same | one frame off at most | one frame off at most |
| Codec | 115.5 to 117.4 dB | 47.0 to 47.7 dB | 34.4 to 36.7 dB | 115.5 to 117.4 dB |
| Each guided branch of a step (v5-Small) | 57.2 to 74.8 dB | 29.5 to 47.3 dB | 25.6 to 40.2 dB | 28.6 to 47.4 dB |
| Velocity, v5-Small / v5-Small-MF | 49.7 / 57.0 dB and up | 18.5 / 25.8 dB and up | 15.2 / 29.1 dB and up | 21.4 / 33.1 dB and up |
| Latent after every step, v5-Small / MF | 19.5 / 47.4 dB and up | 7.3 / 11.4 dB and up | 8.8 / 8.2 dB and up | 11.0 / 18.4 dB and up |
| Whole synthesis, v5-Small / MF | 12.0 / 21.3 dB and up | 1.3 / 4.9 dB and up | 0.7 / 2.9 dB and up | 1.8 / 9.0 dB and up |

The int8 column is of its blocks of 32; it rounds rows since 2026-12-13 (The int8 products, below). A rounded
product moves a step's velocity a little, and the steps carry it on into another take of the same
sentence, as Q8_0's weights alone do at f32 and a GPU's rounding does in speech.cpp; the audio is then far from the
official waveform. The CER of `bench/cer.py`, speech-bench's 20 Japanese sentences with seeds 1 and 2 in the voice file
(40 takes, 1,206 characters, one error 0.08 points), says it is the same speech:

| | f32 | bf16 | int8 |
|---|---|---|---|
| v5-Small-MF, 4 steps | 1.74% | 1.82% | 1.16% |
| v5-Small, 40 steps | 1.00% | 1.08% | 0.91% |

`bench/precision-runs.sh`, the 20 sentences of the baseline script (151.9 s of speech), RTFx and peak memory:

| Run | f32 | bf16 | int8 |
|---|---|---|---|
| v5-Small-MF, 4 steps, 4 threads | 2.18 | 3.02 | 4.03 |
| v5-Small, 40 steps, 4 threads | 0.340 | 0.543 | 0.750 |
| v5-Small, 16 steps, 4 threads | 0.728 | 1.124 | 1.549 |
| v5-Small-MF under `CPUQuota=150%`, 2 threads | 1.68 | 2.46 | 3.25 |
| v5-Small, 40 steps, same | 0.246 | 0.394 | 0.508 |
| v5-Small, 16 steps, same | 0.535 | 0.841 | 1.093 |
| Peak memory, v5-Small-MF / v5-Small | 3.12 / 3.15 GiB | 2.99 / 3.03 GiB | 2.39 / 2.41 GiB |

The same script on 0308039, after the changes of Codec, The DiT's attention, Threads and The int8 products below
(2026-12-13, booted 2026-12-12 15:55 UTC, steal 0%; the CER was not measured again, as the audio moved only by the
snake's rounding, about 1e-6):

| Run | f32 | bf16 | int8 |
|---|---|---|---|
| v5-Small-MF, 4 steps, 4 threads | 2.64 | 4.54 | 6.41 |
| v5-Small, 40 steps, 4 threads | 0.362 | 0.614 | 0.867 |
| v5-Small, 16 steps, 4 threads | 0.797 | 1.356 | 1.915 |
| v5-Small-MF under `CPUQuota=150%`, 2 threads | 1.93 | 3.29 | 4.38 |
| v5-Small, 40 steps, same | 0.274 | 0.466 | 0.629 |
| v5-Small, 16 steps, same | 0.599 | 1.018 | 1.377 |
| Peak memory, v5-Small-MF / v5-Small | 3.12 / 3.15 GiB | 2.99 / 3.03 GiB | 2.13 / 2.20 GiB |

The same script on 9062993, after the fused residual units and int8's rows (Codec and The int8 products, below;
2026-12-13, booted 07:02 UTC, steal 0%; f32's and bf16's CER carried over, their audio unchanged, and int8's that of
the trial build with the same audio):

| Run | f32 | bf16 | int8 |
|---|---|---|---|
| v5-Small-MF, 4 steps, 4 threads | 2.69 | 4.79 | 7.69 |
| v5-Small, 40 steps, 4 threads | 0.361 | 0.614 | 0.984 |
| v5-Small, 16 steps, 4 threads | 0.800 | 1.369 | 2.205 |
| v5-Small-MF under `CPUQuota=150%`, 2 threads | 2.00 | 3.48 | 5.51 |
| v5-Small, 40 steps, same | 0.273 | 0.466 | 0.728 |
| v5-Small, 16 steps, same | 0.602 | 1.029 | 1.621 |
| CER, v5-Small-MF / v5-Small | 1.74 / 1.00% | 1.82 / 1.08% | 1.24 / 0.91% |
| Peak memory, v5-Small-MF / v5-Small | 3.12 / 3.15 GiB | 2.99 / 3.03 GiB | 1.99 / 2.01 GiB |

0.1.6's table, on 955ab85 (2026-12-15, steal 0%): f32 on one c4d-highcpu-4 in asia-northeast1-b (booted 2026-12-14
18:22 UTC) through `bench/precision-runs.sh`, bf16 and int8 on another in us-central1-a (booted 18:29 UTC) through the
same rows, each run once; the CER on two more, the audio of #7 and #9 having moved:

| Run | f32 | bf16 | int8 |
|---|---|---|---|
| v5-Small-MF, 4 steps, 4 threads | 2.855 | 5.322 | 9.336 |
| v5-Small, 40 steps, 4 threads | 0.397 | 0.723 | 1.323 |
| v5-Small, 16 steps, 4 threads | 0.871 | 1.598 | 2.882 |
| v5-Small-MF under `CPUQuota=150%`, 2 threads | 2.128 | 3.937 | 6.408 |
| CER, v5-Small-MF / v5-Small | 1.66 / 1.00% | 1.66 / 1.00% | 1.33 / 1.00% |
| Peak memory, v5-Small-MF | 2,067 MiB | 2,068 MiB | 1,386 MiB |

`bench/readme-numbers.py` on the second machine right after gave int8 9.328, 1.309 and 2.870 (40 and 16 steps computed
from 8) and 6.670 under the quota, bf16 5.299, 0.721, 1.590 and 3.934.

Against the peak of the instruction each precision runs on (`bench/share.py`), the sampling's products ran at 78 to
81% of the float32 FMA's at f32, 61 to 66% of vdpbf16ps's at bf16 and 43 to 46% of vpdpbusd's at int8, and the
codec's at 66%, 43% and 29%: int8 pays a scale and a conversion per block of 32 inputs, its tiles keep 6 rows, and each
product's input is rounded or quantized once, so the products gain less than the instructions' 2 and 4 times; the
codec's work outside the products takes the same time at every precision. Run alternately with cf00caf's worker, before the precisions, f32 is
1.5% slower (RTFx 2.18 against 2.22 on v5-Small-MF, sampling and codec alike); the cause is not yet found.

### Load

Loading packs every weight for the kernels; the files are mapped and read as they are packed. On the development
machine under `CPUQuota=150%` with 2 threads, the file in the page cache, a short `say` alternately with the previous
build (2026-12-12, 3 rounds each within 0.03 s, steal 0%): before, packing ran on one thread and converted half
precision a value per call, which perf put at about half of a short request's time; after, the tiles are packed on
every thread and converted 16 at a time. The audio and voice files came out equal byte for byte at every precision.

| Load | Before | After |
|---|---|---|
| v5-Small-MF, Q8_0 file, int8 | 1.58 s | 0.55 s |
| v5-Small-MF, Q8_0 file, f32 | 2.26 s | 0.74 s |
| v5-Small-MF, F16 file, f32 | 1.52 s | 0.96 s |
| v5-Small, packing the caption encoder on the first caption | 0.73 s | 0.23 s |

From disk, the page cache dropped, a Q8_0 load took 4.55 s before and after: the disk (about 370 MB/s) sets the
pace, and `madvise(MADV_WILLNEED)` over the file gained nothing, so it was not kept.

### Codec

Where the codec's time went, timed around each of its operations on the development machine under `CPUQuota=150%`
with 2 threads, the 20 sentences of the baseline script, v5-Small-MF at 4 steps (2026-12-13, irodori-cpu e31507e):

| Work | int8 (Q8_0 file) | f32 (F16 file) |
|---|---|---|
| conv1d | 14.16 s (47.9%) | 36.73 s (65.1%) |
| A new zero-filled buffer for each layer | 6.84 s (23.2%) | 6.95 s (12.3%) |
| Snake | 3.46 s (11.7%) | 3.76 s (6.7%) |
| Transposed convolution | 2.21 s (7.5%) | 5.93 s (10.5%) |
| Copying the input of each residual unit | 1.99 s (6.7%) | 2.10 s (3.7%) |
| Residual add, on one thread | 0.84 s (2.8%) | 0.89 s (1.6%) |

The codec now keeps three buffers of its largest layer for a sentence, left uninitialized; the snake writes into the
next layer's input, and the residual add runs on every thread. The products' rounded inputs are left uninitialized
too. Run alternately with e31507e, 3 rounds each, on the same machine and sentences (booted 2026-12-12 15:55 UTC,
AVX-512 kernels, steal 0%), the medians and, for the codec, the seconds summed over the sentences:

| Run | RTFx before | RTFx after | Codec before | Codec after | Peak memory before / after |
|---|---|---|---|---|---|
| int8, under `CPUQuota=150%`, 2 threads | 3.315 | 3.798 | 31.32 s | 25.45 s | 2,443 / 2,151 MiB |
| f32, same | 1.736 | 1.848 | 58.14 s | 52.97 s | 3,191 / 3,191 MiB |
| int8, 4 threads | 4.106 | 5.728 | 26.93 s | 16.63 s | 2,444 / 2,152 MiB |
| f32, 4 threads | 2.243 | 2.571 | 46.48 s | 37.78 s | 3,191 / 3,191 MiB |

The rounds of each build were within 3% of each other. The products' inputs alone gained 3% of the codec's time at int8
on 4 threads and nothing beyond the spread in the other runs. The checks gave the same values to every digit printed,
and `say` the same audio byte for byte at every precision. The sampling's time did not move.

The snake then took sin^2 by one polynomial, where it had squared a sine of two (`sin2_ps`). Alternately with 4904b02,
3 rounds each: at int8 under `CPUQuota=150%` with 2 threads the codec took 24.76 s where it took 25.40 (RTFx 3.809 to
3.869), and 16.39 s where it took 16.60 on 4 threads; the rounds of each build were within 0.5%. Halving the
arithmetic gained this little, so the snake is mostly bound by memory, reading and writing each layer's activations;
what would speed it further is fusing it with the next product's rounding of its input. The codec's checks moved by
0.3 dB at most (115.6 to 117.3 dB at f32), and the encoder's not at all.

Every snake of the decoder now comes with the convolution after it (`snake_conv1d`, `snake_conv_transpose`): at bf16
and int8 the product's input is rounded from the snake a row at a time, so the snake is never written out and read
back; at f32 it is written first, as before. The audio is the same byte for byte at every precision. Alternately with
b73f456, 3 rounds each:

| Run | RTFx before | RTFx after | Codec before | Codec after |
|---|---|---|---|---|
| int8, under `CPUQuota=150%`, 2 threads | 4.060 | 4.167 | 24.72 s | 23.70 s |
| int8, 4 threads | 5.859 | 6.079 | 16.40 s | 15.46 s |
| f32, under `CPUQuota=150%`, 2 threads | 1.905 | 1.908 | 52.29 s | 52.29 s |

Each operation of the codec timed on mf-long at int8 with 4 threads (0989123, 2026-12-13): conv1 ran at 56 to 74% of
vpdpbusd's peak, but in the two largest blocks (192 channels at 24 kHz and 96 at 48 kHz, 450 MB a layer for its
24.4 s) conv2, a linear layer, ran at 20 to 34%, and conv2 and the residual add took 0.46 of the codec's 2.35 s: each
streamed the layer through memory again. perf put a third of the rounding of the products' inputs on the load of the
activations. Converting the int8 sums once a convolution's tap instead of once a block of 32 (wrong values, timed only)
made the codec 8% faster and a step of the DiT 9%, so the scales are not where int8 loses most.

A residual unit is now one kernel (`residual_unit`): conv1's input is rounded for all rows, as its taps reach across
them, and then each chunk of 96 rows goes through conv1, the snake and rounding of its output, conv2 and the sum while
it is in the cache. Its values are its parts' to the bit (`kernels-check`), the audio is the same byte for byte at every
precision, and the codec needs two buffers where it kept three. Alternately with 0989123, 3 rounds each:

| Run | RTFx before | RTFx after | Codec before | Codec after | Peak memory before / after |
|---|---|---|---|---|---|
| int8, under `CPUQuota=150%`, 2 threads | 4.333 | 4.685 | 22.62 s | 19.81 s | 2,182 / 2,140 MiB |
| f32, same | 1.916 | 1.996 | 51.65 s | 48.55 s | 3,190 / 3,191 MiB |
| int8, 4 threads | 6.345 | 6.809 | 14.72 s | 13.12 s | 2,183 / 2,140 MiB |
| f32, 4 threads | 2.619 | 2.701 | 37.08 s | 35.29 s | 3,191 / 3,190 MiB |

The rounds of each build were within 0.9% of each other; the sampling's time did not move.

The three units of a block are then one call (`residual_units`): where the products round their input, each unit
rounds the next one's from its sums as it writes them, into a second set of scratch buffers, which spares reading the
layer back for it. At f32 the next unit's snake would need another buffer of the layer, so f32 writes each snake1 to
work as before. The values are again their parts' to the bit and the audio the same byte for byte. Alternately with
644403c, 3 rounds each, int8: under `CPUQuota=150%` with 2 threads RTFx 4.700 to 4.841 (codec 19.77 to 18.87 s), on 4
threads 6.829 to 6.956 (codec 13.10 to 12.67 s); the rounds were within 0.4%, and the peak memory stayed at 2,140 MiB.

### The DiT's attention

perf on the worker at int8 under `CPUQuota=150%` with 2 threads, after the codec's changes above (2026-12-13): the
int8 products 58% of the time, the attention 11% (a third of the sampling, as it runs in float32 at every precision),
the snakes 11% and the rounding of the products' inputs 5%. Its sum of the values weighted by the scores took one query
at a time, each of its four vectors (64 values a head) waiting on its own latency; it now takes four queries at once,
each value vector loaded once for them, in the same order of sums, so the audio is the same byte for byte at every
precision. Alternately with 94bf8af, 3 rounds each, the 20 sentences, v5-Small-MF at 4 steps:

| Run | RTFx before | RTFx after | Sampling before | Sampling after |
|---|---|---|---|---|
| int8, under `CPUQuota=150%`, 2 threads | 3.861 | 4.056 | 13.43 s | 11.61 s |
| f32, same | 1.862 | 1.908 | 27.85 s | 26.02 s |
| int8, 4 threads | 5.783 | 5.866 | 8.91 s | 8.55 s |

### Threads

`parallel_for` started and joined its threads on every call: 2,840 calls for one short `say`, and threads started
empty took 0.03 s of its 1.2 s on 2 threads and 0.06 s on 4 (2026-12-13). The threads are now kept for the run and
sleep on a condition variable between calls, since spinning would spend a container's CPU quota; a nested call runs on
its caller's thread. The audio is the same byte for byte on 2 and 4 threads. Alternately with b2ff674, 3 rounds each,
the 20 sentences, v5-Small-MF at 4 steps:

| Run | RTFx before | RTFx after | Sampling before | Sampling after |
|---|---|---|---|---|
| int8, under `CPUQuota=150%`, 2 threads | 4.164 | 4.198 | 11.59 s | 11.31 s |
| f32, same | 1.908 | 1.918 | 26.10 s | 25.80 s |
| int8, 4 threads | 6.080 | 6.151 | 8.54 s | 8.31 s |

The codec's time did not move; its calls are few and long.

### The int8 products

Each block's integer sums now start from the block's correction (-128 times the weights' sum, which vpdpbusd's
unsigned inputs call for) instead of zero, which spares a subtraction per row and block; the sums are exact, so the
audio is the same byte for byte. Alternately with e0e58c4, 3 rounds each, int8: under `CPUQuota=150%` with 2 threads
RTFx 4.189 to 4.240 (sampling 11.46 to 11.16 s, codec 23.72 to 23.59 s), on 4 threads 6.175 to 6.220.

Tried in the same runs and not kept: adding conv2's output to the residual as the product stores it, which spares the
separate add and a buffer's write. It gained on 4 threads (codec 15.32 to 15.01 s) but lost under the quota (23.59 to
24.26 s), where the parallel add had run beside the products' memory traffic; f32 did not move.

Each product's rounded input was allocated for it, and the codec's largest (46 MB for 10 s of speech) came from the
system afresh each time, to be faulted in page by page; it is now kept for the thread and grown as needed. Alternately
with 6d66b52, 3 rounds each, int8: under `CPUQuota=150%` with 2 threads RTFx 4.234 to 4.288 (codec 23.55 to 23.14 s),
on 4 threads 6.226 to 6.295; the peak memory rose from 2,151 to 2,158 MiB, and the process keeps that storage between
sentences. The codec's buffers are kept too, grown to the longest sentence so far: in the same runs, which
alternated the three builds, RTFx 4.288 to 4.424 under the quota (codec 23.14 to 22.03 s) and 6.295 to 6.446 on 4
threads, for a peak of 2,183 MiB. An idle worker then holds about 55 MB a second of its longest sentence, 0.55 GB for
10 s and 1.3 GB for 24 s, against the 5.5 GiB all of Muse's processes can use; the user chose the speed
(2026-12-13). Since the residual unit was fused (Codec, above) the buffers are two, about 37 MB a second of
the longest sentence; since the last blocks run in time chunks (#6) they hold blk.1's output alone, about 9 MB a
second, and each thread keeps two chunk buffers of about 2.5 MB. The DiT keeps a step's buffers too (#9), a few MB a
second of the longest sentence for each branch.

int8 then took one scale for each row, where it had one for each block of 32 values as Q8_0 has: a weight's output
channel of a tap, rounded again from a Q8_0 file's values when it is packed, and a frame of a product's input. A
term's integer sums are converted to float32 once instead of once a block, which had taken about a tenth of the
products' time (timed with the conversions dropped: the codec 8% faster, a step of the DiT 9%). The plain kernels round
and sum the same way and agree to the bit. Against the official dumps the codec came 23.2 to 33.6 dB away on every
dump of both models (27.7 to 37.0 with the blocks), each guided branch 21.0 dB and up (25.6) and a step's velocity
9.2 dB and up (15.2), so `tests/bounds.h` holds int8 to 20, 18 and 8 dB; the 30 dB it had held the codec to had been
set from v5-Small-MF's dumps alone, and v5-Small's noise-kv was already at 27.7. `bench/cer.py`, int8 on 48a2081 and
on a trial build that gave the same audio as this one byte for byte (2026-12-13):

| | Blocks of 32 | Rows | The codec's rows alone |
|---|---|---|---|
| v5-Small-MF, 4 steps | 1.24% | 1.24% | 1.16% |
| v5-Small, 40 steps | 1.00% | 0.91% | 1.00% |

The same speech, so the user chose rows for the codec and the DiT alike (2026-12-13). Alternately with 48a2081, 3
rounds each, int8: under `CPUQuota=150%` with 2 threads RTFx 4.845 to 5.531 (codec 18.96 to 16.37 s, sampling 11.24
to 9.91 s), on 4 threads 6.950 to 7.874; the rounds were within 0.3%. The peak memory fell from 2,140 to 2,039 MiB,
and loading a Q8_0 file at int8 took 0.9 s where it took 0.5 under the quota, as its values are rounded again. Reading
a Q8_0 block and rounding a row 16 values at a time, with the same values, then brought one short `say` under the
quota with 2 threads to 0.62 to 0.66 s, where it had taken 1.12 to 1.13 s, and 0.77 to 0.78 s before the rows (3
rounds each, alternately).

### Voices from a caption

v5-Small with a voice caption at int8, five seeds each, the sentence of `skills/irodori-cpu/scripts/candidates.py`
(12.04 s of speech whatever the seed, since the length is predicted from the text and caption alone), on the
development machine (2026-12-12): the median F0 and spectral centroid of the voiced frames, a rough measure.

| Caption | Median F0 | Spectral centroid |
|---|---|---|
| 落ち着いた低い男性の声 | 105 to 122 Hz | 1,119 to 1,739 Hz |
| 明るく若い女性の声 | 233 to 258 Hz | 1,184 to 1,436 Hz |
| none (v5-Small-MF) | 170 to 224 Hz | 1,307 to 1,798 Hz |

The caption sets the kind of voice, and the seed moves its pitch by about 15% and its timbre, so candidates differ
within the caption. A voice file from one 12.04 s candidate is 39,168 bytes.

### idunafu's changes (#5 to #12)

idunafu's issues #5 to #12 proposed, each on a branch of 0.1.5, the page releases and embedding prefetch of the load,
the packing on every thread, the codec's time chunks and fused snakes, the int8 tiles of 8 by 48, the DiT's grouped
projections and fused modulation, the attention's tiles and segments, and the profilers; they were merged with the
changes their commits name (ba113c8 to 95bc220, then 32c26e6). On the development machine (2026-12-15, booted
2026-12-14 15:11 UTC):

- The audio was the same byte for byte as the commit before, in 24 runs (`say` at every precision and file, voice or
  none, 2 and 3 threads, a two-character text, v5-Small with a caption and with a voice), after every commit but #7
  (conv_out's sums in another order at f32 and bf16, and tanh) and #9 (FMA in the DiT's norms, RoPE and gated adds).
  The chunked decoder gave the whole layers' samples to the bit on every dump at 2 and 3 threads, and on 1, 2 and 7
  frames.
- Against the official dumps every stage came as close as on 0.1.5, at every precision: the codec's blocks to the
  same 0.1 dB, the DiT's branches within 1.4 dB (int8's lowest 26.3 dB where it was 24.9), the text and speaker as
  before. bf16's codec on noise-kv (39.6 dB) and int8's whole synthesis (-4.8 dB on noise-kv) failed their bounds on
  0.1.5 already; the bounds were changed (cebbd58).
- `bench/cer.py` with 6 seeds (120 takes, 3,618 characters), v5-Small-MF at int8: 1.80% on 0.1.5 and 2.07% merged.
  10 of the 75 errors are one take, which said 移動がスムーズです for 移動が少なくて済みます; the rest is within a
  character of 0.1.5's. Seeds 7 to 12 gave 1.63% on both builds, so over 12 seeds (240 takes) 0.1.5 had 1.71% and
  the merged build 1.85%.
- Run alternately, 3 rounds each, the 20 sentences (152.0 s of speech), v5-Small-MF's Q8_0 file at int8 under
  `CPUQuota=150%` with 2 threads, steal 0%. The rounds of each build were within 0.2%.

  | Build | RTFx | Sampling | Codec | Peak memory | A short `say` |
  |---|---|---|---|---|---|
  | 0.1.5's main (659f24e) | 5.516 | 9.87 s | 16.41 s | 2,039 MiB | 1.7 s |
  | Merged (32c26e6) | 6.680 | 7.29 s | 14.31 s | 1,385 MiB | 1.3 to 1.4 s |
  | Merged, linear layers not split by columns alone | 6.621 | 7.53 s | 14.30 s | 1,385 MiB | 1.3 to 1.4 s |
  | Merged, transparent huge pages asked for every packed weight and buffer | 6.709 | 7.35 s | 14.22 s | 1,385 MiB | 1.3 s |

  The huge pages gained 0.4%, less in the sampling than without them, and whether Muse's kernel gives them is not
  known; they were not kept.
- `bench/stage-profile.cpp` on the merged build, 250 frames at int8: the DiT's products run at 950 G operations a
  second on one thread and 1,830 to 1,930 on 2 and 4, about nine tenths of vpdpbusd's peak, and the attention takes a
  fifth of a step. Under `CPUQuota=150%` an operation that runs for long between the quota's periods looks slower than
  it is (the FFN's gate and up at 1,237 where the others ran at 1,834), so shares are taken without the quota. The
  decoder's blk.0 and blk.1, which run on whole layers, take 26% of its time at 1,380 to 1,400 G operations a second
  on 2 threads, more than the chunked blocks after them, so chunking them too has little to gain.
- The same profiler on one core (`taskset -c 0`, 1 thread, 2026-12-15), where nothing shares the core: the decoder's
  products ran at 900 to 965 G operations a second in the residual units of 384 and 768 channels and the up
  convolutions, as the DiT's do, and its residual units of 192 and 96 channels at 816 and 657 G operations a second
  over the whole unit. perf put 84% of the decoder's time in the int8 tiles, 99% of it in their inner loop, and 15% in
  the snakes, the rounding of the products' inputs and the residual sums, which the narrow units have 2 to 8 times as
  much of for each multiply-add. The tiles' panels aligned to 64 bytes ran at the same speed. So the products run near
  the peak everywhere, and what a narrow unit loses is its element-wise work.

### SSE4.1 kernels on Xeon w5-3423

An x86-64 SSE4.1 kernel set (`src/kernels/sse41.h`, `sse41.cpp`, `sse41-pack.cpp`, `sse41-products.cpp`) was added for
CPUs without AVX2 (Intel Atom/Celeron/Pentium Silver, older Core/Xeon, `x86-64-v2` VMs), built strictly with `-msse4.1`
(zero VEX, EVEX, YMM or ZMM instructions across all three object files).

- **5×8 register blocking and tap-outer L1d tiling**: `5×8` tiles (`10` accumulators + `2` weight vectors + `1`
  broadcast + `2` temps = `15/16` XMMs, zero inner-loop spills) with `kChunk = 90` for both `F32` and `int8`
  (`pmovsxbw` + `pmaddwd` + `paddd`). For `F16` weights (no F16C), `cvtph_ps` (verified bit-exact across all 65,536
  half-precision bit patterns) widens each `in × 8` panel once per tap into a small thread-local scratch buffer
  (40–117 KB) before the row loop, keeping peak RSS unchanged (`1,951 MiB`) while cutting `f32` sampling time nearly in
  half (`23.39 → 12.27 s`, raising 3-sentence `f32` RTFx from `0.392 → 0.537`).
- **Attention and ops**: `4×4` key transposes, `5×8` `Q*K^T` scoring, `vh` packed in `[d_block][n_kv][8]` slices with
  `weigh_values_8<5>`, 2-way unrolled softmax `exp_ps`, SSSE3/SSE3 4-row `run_rows_out1` (`phaddd`/`haddps`), SSE3
  `addsubps` RoPE, and SSE4.1 `roundps`/`blendvps` `snake`/`tanh`/quantization.
- **Dispatch**: `AVX-512 → AVX2 / AVX2-VNNI → SSE4.1 → plain`; `f32` and `int8` run on SSE4.1 while `bf16` remains
  refused. `IRODORI_KERNELS=sse41` selects it explicitly and `kernels-check` verifies all four x86 backends.

Measured on Intel Xeon w5-3423 (2026-12-15, GCC 16.2.1, Release, 4 threads pinned to CPUs 4–7, steal 0.00%, v5-Small-MF
at 4 steps, 3-sentence subset = 16.3–16.4 s of speech):

| Kernel set | Precision | RTFx | Sampling (s) | Codec (s) | Load (s) | Peak RSS (MiB) |
|---|---|---|---|---|---|---|
| `sse41` | `int8` (Q8_0) | 0.893 | 7.473 | 9.985 | 0.8 | 1,265 |
| `sse41` | `f32` (F16) | 0.537 | 12.266 | 17.354 | 0.4 | 1,951 |

On the 2.00 s short sentence (`4t`), `plain f32` ran at `0.13` RTFx (`15.14 s`), `sse41 f32` at `0.50` RTFx (`4.02 s`,
`3.8×` faster), and `sse41 int8` at `0.73` RTFx (`2.81 s`, `5.4×` faster). `kernels-check` passed in Release, Debug and
Clang ASan+UBSan (`141–149 dB` `int8` vs `plain` due to non-FMA `mul+add` vs `fma`, `127.9–130.9 dB` attention,
bit-exact fused `linear_group` and `residual_units`); seeded `f32` `say` WAV matched `avx2` within 1 LSB (`94.04 dB`).

### Open questions

- f32 became 1.5% slower than cf00caf during the cleanup before the precisions (above); the cause is not found.
- bf16's products ran at 43 to 66% of vdpbf16ps's peak (above), before the changes of idunafu; not measured again.
- On mf-long the predicted length is 611 frames where the official code gives 610.
- On Muse the codec took 61 to 64% of a long text's time with 0.1.2 (above), and Muse runs at 0.42 to 0.45 of the
  development machine's speed under `CPUQuota=150%`: each of its vCPUs computes and reads memory at about 0.4 of that
  machine's core (the probe above), so a gain there carries over. 0.1.7 ran 1.20 times as fast as 0.1.5 there (above),
  as on the development machine. Its products run near vpdpbusd's peak, so what is left is less work: fewer steps, or a
  smaller codec.
- On Muse a load from disk takes the bytes it packs (about 1.04 GB) over the disk's speed: about 6 s in its burst and
  13 to 21 s at its 55 MB/s after it, and the balloon leaves no room to keep the file cached; fewer bytes are what
  would make it faster. The embedding rows are read alone since 14339e6, not yet measured on Muse. Why one `say` of
  0.1.0 took 14 s where a worker was ready in 5.2 s is not known.

## Code

- Comments are English, few, and say only what the code cannot: a quirk and the failure it causes, a measured value with
  its condition and date, a constraint, or why the simpler way was rejected.
- A file approaching 500 lines calls for a review of its responsibilities; split it along a coherent part.
- No fallback that hides itself: what runs slower than it should says so.
- A failing test points to a defect; no test fails on a deliberate change of wording, a name or a configured value.

## Workflow

- Commit to main as the work goes, with one English sentence in the imperative and a body that says what and why.
- The README is short and Japanese first; README.en.md follows it. What a user looks up goes to docs/, in Japanese;
  what a developer needs, the measurements included, stays in this file.
- A release: raise the version in CMakeLists.txt, commit, and push the tag `v<version>`; the workflow publishes it
  (`release` skill).

## Skills

Skills live in `skills/`. Whenever a task matches one, use it; each holds steps these rules do not repeat.

- `irodori-cpu`: for the people who use irodori-cpu, and their agents on Muse: installing it, making a voice file,
  reading a sentence or a long text aloud. It is what the README's Muse section points to; keep it true to the
  release.
- `release`: the version, the tag, the maintainer's signature, the keys, and checking the published release with
  install.sh and `update`.
- `docs`: a change that alters what a user does or sees, and writing README.md, README.en.md or `docs/`.
- `speed-up`: making a stage faster or smaller, checking its output, timing it, and measuring on Muse.
