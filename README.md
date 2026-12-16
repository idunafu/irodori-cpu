<p align="center"><img src="docs/images/banner.png" alt="irodori-cpu" width="768"></p>

<p align="center">
  CPU だけで動く Irodori-TTS 向けの高速ランタイム。Muse でも使えます
</p>

<p align="center">
  <a href="#インストール">インストール</a> ·
  <a href="#クイックスタート">クイックスタート</a> ·
  <a href="#muse-で使う">Muse で使う</a> ·
  <a href="#モデル">モデル</a> ·
  <a href="#コマンド">コマンド</a> ·
  <a href="#精度と速度">精度と速度</a> ·
  <a href="#ドキュメント">ドキュメント</a>
</p>

<p align="center">
  日本語 · <a href="README.en.md">English</a>
</p>

<p align="center">
  <a href="https://github.com/nyosegawa/irodori-cpu/actions/workflows/build.yml"><img src="https://img.shields.io/github/actions/workflow/status/nyosegawa/irodori-cpu/build.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="https://github.com/nyosegawa/irodori-cpu/releases/latest"><img src="https://img.shields.io/github/v/release/nyosegawa/irodori-cpu?style=flat-square" alt="最新のリリース"></a>
  <img src="https://img.shields.io/badge/Linux-x64%20%C2%B7%20CPU-lightgrey?style=flat-square" alt="Linux x64 の CPU">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-green?style=flat-square" alt="Apache License 2.0"></a>
</p>

irodori-cpu は、日本語の音声合成モデル [Irodori-TTS](https://github.com/Aratako/Irodori-TTS) の v5-Small と v5-Small-MF を、GPU のないコンピュータで動かすプログラムです。録音した人の声で読み上げることも、声や話し方を言葉で指定することもできます。

- **CPU だけで速く動きます。** 4 vCPU の AMD EPYC では、v5-Small-MF が1秒で11秒分の音声を作ります。精度を `f32` にしても3.6秒分で、speech.cpp を CPU で動かすより約9.5倍速く動きます。
- **バイナリ1つで動きます。** Python も CUDA も要りません。モデルは初めて使うときに取得します。
- **speech.cpp の worker の代わりに使えます。** `speech worker` と同じ JSON Lines でやりとりし、モデルのファイルと voice file も共通です。
- **公式の実装と照合しています。** テキストの正規化から音声まで、各段階の出力を公式の実装と比べています。

1回のリクエストで作れる音声は60秒までです。それより長い文章は、文に分けて読み、0.3秒の間を空けてつなぎます。前の音声の続きを話す機能には対応していません。

> エージェントへ:このリポジトリを渡されて、読み上げや声づくりを頼まれたら、[skills/irodori-cpu/SKILL.md](skills/irodori-cpu/SKILL.md) を読んで、その手順に従ってください。

## インストール

x86-64 か arm64 の Linux(glibc 2.34 以降)か、Apple シリコンの Mac(macOS 11 以降)で次のコマンドを実行すると、`~/.local/bin/irodori-cpu` に入ります。Linux の arm64 と Mac には 0.2.0 から対応します。

```sh
curl -fsSL https://raw.githubusercontent.com/nyosegawa/irodori-cpu/main/install.sh | sh
```

新しい版が出たら `irodori-cpu update` で更新します。リリースには署名が付いていて、`update` は署名を確かめてから入れ替えます。署名が合わなければ、何も変えずに止まります。install.sh も、ssh-keygen があれば同じ署名を確かめます。鍵の指紋は `SHA256:mfIC586dgdUuOLNQMfOnF/NOy8XO02q46goF0rZiaec` と `SHA256:PrBMLwe/C4OGxpxhO4sX1BF+S9xDHpIAVZ/Al79tFgI` です。0.1.3 以前を使っている場合は、一度 `update` すると、その次の更新から署名が確かめられるようになります。

AVX-512 のない CPU でも動きますが、数倍遅くなります。ソースからビルドするには、CMake と C++17 のコンパイラを用意して `cmake -B build && cmake --build build -j` を実行します。

## クイックスタート

```sh
# モデルを取得する(約1.7 GB。say などにモデルの名前を渡したときも、なければ取得する)
irodori-cpu pull irodori-tts-v5-mf

# 参照音声から voice file を作る
irodori-cpu voice me.wav me.voice.gguf

# その声で読み上げる。[笑い] は v5 のタグ
irodori-cpu say irodori-tts-v5-mf --voice me.voice.gguf --text "[笑い]明日の東京は晴れです。" -o out.wav

# 声と話し方を言葉で指定する(v5-Small だけ)
irodori-cpu say irodori-tts-v5 --voice none --voice-caption "落ち着いた低い男性の声" \
  --instructions "ゆっくり話す" --text "明日の東京は晴れです。" -o out.wav
```

プログラムから使うときは `irodori-cpu worker` を起動します。やりとりの形式は [docs/worker.md](docs/worker.md) にあります。

スレッドは、既定では物理コアの数だけ使います。cgroup で CPU の使える量が制限されていれば、その量に合わせます。Muse のように制限が外から見えない環境では、`--threads` で減らすと速くなります。

## Muse で使う

Muse のエージェントに、このリポジトリの URL とやりたいことを伝えます。

```text
https://github.com/nyosegawa/irodori-cpu で「今日はいい天気ですね。」と読み上げて。
```

エージェントが irodori-cpu を入れて読み上げ、音声のファイルを渡します。作った音声と声は `/home/hatch/irodori/` に保存されるので、VM が入れ替わっても消えません。

ほかにも次のように頼めます。どの頼み方でも、最初にこのリポジトリの URL を書きます。

- **自分の声で読ませる。** 1人が話している数秒から数十秒の録音を WAVE ファイルで添付し、「この録音の声を『わたしの声』として登録して」と頼みます。そのあとは「『わたしの声』で読み上げて」と頼みます。
- **声を言葉で作る。** 「落ち着いた低い男性の声を作って」と頼むと、エージェントが候補を5つ作ります。聴き比べて1つ選びます。候補づくりには数分かかります。
- **長い文章を読ませる。** テキストを添付して「この文章を読み上げて」と頼みます。

本人の同意なく、ほかの人の声をまねてはいけません。

Muse の VM は 4 vCPU ですが、使える CPU は1.5個分ほどです。AMD EPYC 9D25 の VM で20文(約140秒分)を読ませると、1秒あたり約3.4秒分の音声を作りました(0.1.8、v5-Small-MF、`int8`、2スレッド)。CPU の違う VM に当たると、2倍ほど遅くなることがあります。

## モデル

| 名前 | 元のモデル | 既定のステップ数 | voice caption | ファイル(q8_0 / f16) |
|---|---|---|---|---|
| `irodori-tts-v5-mf` | [Aratako/Irodori-TTS-v5-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF) | 4 | 使えない | 1.65 / 2.73 GB |
| `irodori-tts-v5` | [Aratako/Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) | 40(guidance あり) | 使える | 1.66 / 2.75 GB |

どちらのモデルも、参照音声の声、声をモデルに任せる `--voice none`、話し方の指示(`--instructions`)、v5 のタグに対応しています。

- ふだんは速い v5-Small-MF を使います。voice caption で声を作るときや、ステップ数と guidance を調整したいときは v5-Small を使います。
- v5-Small で作った声を MF で使うには、その声で読ませた音声から voice file を作ります。
- 名前だけを渡すと Q8_0 のファイルを使います。`irodori-tts-v5-mf:f16` のように `:f16` を付けると F16 のファイルを使います。
- モデルのファイルは speech.cpp と同じフォルダに置くので、speech.cpp と共有できます。

## コマンド

| コマンド | すること |
|---|---|
| `irodori-cpu say MODEL --text TEXT -o OUT.wav` | テキストを読み上げて WAVE ファイルに書く |
| `irodori-cpu worker MODEL` | 標準入力の JSON Lines に答える(speech.cpp の `speech worker` と同じ形式) |
| `irodori-cpu serve MODEL [MODEL]` | OpenAI の音声合成 API(`/v1/audio/speech`)を HTTP で受け付ける |
| `irodori-cpu voice REF.wav... OUT.voice.gguf` | 参照音声から voice file を作る |
| `irodori-cpu options MODEL [--json]` | モデルが受け付けるオプションの名前、型、範囲、既定値を表示する |
| `irodori-cpu pull NAME[:TYPE]...` | モデルを取得して、そのパスを表示する |
| `irodori-cpu update [--check]` | 署名を確かめて最新の版に更新する。`--check` では新しい版があるかだけを表示する |

`say` と `worker` は、speech.cpp と同じ名前のオプション(`--steps`、`--seed`、`--speed` など)を受け付けます。一覧は [docs/options.md](docs/options.md) にあります。

## 精度と速度

`--precision` で、DiT と codec の行列積の精度を選べます。既定の `int8` がいちばん速く、メモリーも少なく済みます。`f32` は、公式の実装にいちばん近い音声を出します。`int8` と `bf16` の音声は、`f32` と比べると同じ文を別のテイクで読んだように聞こえますが、聞き取りやすさは変わりません。どの精度も AVX2 と FMA、F16C、または AVX-512F/BW/VL があれば動きます。AVX-VNNI や AVX512_VNNI がある CPU では `int8` が数倍速くなり、AMX がある Linux の Xeon では `int8` と `bf16` の積を AMX で計算します。

GCP の c4d-highcpu-4(AMD EPYC 9B45、4 vCPU)で20文(約150秒分)を読ませた結果です(2026年12月16日)。速さは、1秒あたりに作れる音声の秒数(RTFx)で表しています。

| | `f32` | `bf16` | `int8` |
|---|---|---|---|
| v5-Small-MF、4ステップ、4スレッド | 3.55 | 6.45 | 11.0 |
| v5-Small、40ステップ、4スレッド | 0.404 | 0.739 | 1.31 |
| v5-Small、16ステップ、4スレッド | 0.919 | 1.68 | 2.96 |
| v5-Small-MF、CPU を1.5個分に制限、2スレッド | 2.61 | 4.70 | 7.73 |
| CER(qwen3-asr-1.7b で聞き取り)、MF / v5-Small | 1.74% / 1.00% | 1.82% / 1.00% | 1.66% / 0.91% |
| ピークメモリ、MF | 1.7 GiB | 1.5 GiB | 0.9 GiB |

同じ CPU で speech.cpp の worker を動かすと、v5-Small-MF は0.374、v5-Small の40ステップは0.094でした。公式の実装との照合の結果は [docs/accuracy.md](docs/accuracy.md) にあります。

## ドキュメント

- [docs/options.md](docs/options.md):コマンドとリクエストのオプション、精度の選び方
- [docs/worker.md](docs/worker.md):worker のプロトコル
- [docs/serve.md](docs/serve.md):OpenAI の音声合成 API として使う方法
- [docs/accuracy.md](docs/accuracy.md):公式の実装との照合と、速度の測り方
- [AGENTS.md](AGENTS.md):開発者向けの設計と測定の記録(英語)

## ライセンス

irodori-cpu のコードは Apache License 2.0 です([LICENSE](LICENSE))。

モデルのファイルは、[speech.cpp](https://github.com/nyosegawa/speech.cpp) が変換して Hugging Face に置いたものです。中身は Aratako の [Irodori-TTS v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) か [v5-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF) と、codec の [Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim) と、テキストのエンコーダです。どれも MIT License です。

Irodori-TTS には倫理上の制限があります。本人の同意なく声をまねることと、人をだます音声を作ることは禁じられています。使う前にモデルカードを読んでください。
