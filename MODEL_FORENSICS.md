# TinyASR Russian model forensics

Audit date: 2026-12-30  
Tiny code baseline: `0093b34717d16de8556c602a4f9ec266c86831c5`  
Upstream tinyasr base: `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`  
Scope: research/documentation/evidence only. No model weights were trained, fine-tuned, quantized, repacked into different values, or otherwise changed.

This report deliberately distinguishes:

- **model evidence** — tensor/config/source facts;
- **runtime evidence** — executable behavior and benchmarks on the audit VM;
- **wrapper evidence** — Tiny bridge/UI/resampler/IPC behavior;
- **unknowns** — facts not present in licensed/public artifacts.

Nothing below is inferred merely from the architecture name.

---

## 1. Executive summary

The deployed Russian model is the upstream `TelegramMessenger/TinyASR` `en-ru-uk.tzf` artifact, format `TZF3`, Apache-2.0 redistributed runtime quantized model. It is not a generic ONNX/CTC model and not the newer Zapformer format. It is a causal Zipformer2 encoder plus a transducer/TDT decoder with an optional LSTM correction and an end-of-turn head.

Important measured facts:

| area | result |
|---|---|
| runtime model file | 38,257,705 bytes, SHA256 `78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69` |
| tensor values | 63,260,574 |
| tensor payload bytes | 38,167,728 |
| int4 / int8 / f32 values | 56,391,808 / 6,679,496 / 189,270 |
| float32-equivalent tensor bytes | 253,042,296 |
| warm model load p50 / p95 | 0.503 / 0.566 s |
| RSS immediately after load p50 | 59,856 KiB |
| 30.582 s FLAC inference | 1.110 s engine elapsed, RTF 27.54x |
| coarse inference peak RSS | 84,320 KiB |
| dominant CPU hotspot | integer GEMM/dequant kernels, 53.36% of grouped flat perf samples |
| FLEURS validation RU subset | n=356, WER 5.9917%, CER 2.1196% |
| synthetic robustness heldout | n=66 speech rows, WER 23.0723%, CER 13.5963% |
| controlled fast160 synthetic tempo | pooled WER 27.1889% vs clean 18.8940%; paired mean row WER delta +10.573 pp, CI95 [+3.544,+20.053] pp |
| human whisper / accent labels / exposed confidence | BLOCKED, not claimed |

The largest reproducibility caveat is training data: the public card and training examples do **not** publish exact Russian training corpus composition, speaker/domain distribution, split construction, or original augmentation mixture. Therefore model weaknesses must be treated as measured behavior, not proven training-corpus causes.

---

## 2. Artifact provenance, hashes, licenses

Machine-readable source: `research/model-forensics/inventory/artifact-manifest.json`.

| artifact | bytes | SHA256 | role | license evidence |
|---|---:|---|---|---|
| `en-ru-uk.tzf` | 38,257,705 | `78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69` | ASR Zipformer/TDT/EOT model | Apache-2.0 in TelegramMessenger/TinyASR |
| compressed upstream `.tzf.gz` | — | `5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53` | distribution artifact | same |
| `silero_vad.onnx` | 2,204,103 | `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31` | voice activity detector | upstream Silero VAD MIT; redistributed in TinyASR |
| compressed upstream VAD `.gz` | — | `4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13` | distribution artifact | same |
| `tinypar.tpar` | 809,036 | `0a1d94dd4580a67ba3a38946ff66681e2640bf02e411604410a12b6103896ac9` | paragraph/line-break formatter | Apache-2.0 redistribution in TinyASR |
| compressed upstream tinypar `.gz` | — | `cc84c450dd4e4fd84932e09f1e4154cced22ce2026a2e949d26ceeca072a4d50` | distribution artifact | same |

Provenance chain:

1. Runtime compressed models are downloaded from `https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/...` by `scripts/download_models.py`.
2. The HF checkpoint manifest identifies `en-ru-uk` as architecture `zipformer`, weight origin `original`, layout `training`.
3. The corresponding public float32 checkpoint is `checkpoints/float32/en-ru-uk/model.safetensors`, 264,887,600 bytes, SHA256 `e5c47d158af0c31fe0dde7471876b967f6b0cadb99964caa9e2e3108dc72f461`.
4. The float32 checkpoint was not needed for this audit and was not modified.
5. Hugging Face repository metadata observed during the audit: public non-gated repo `TelegramMessenger/TinyASR`, library `tinyasr`, revision SHA `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`, last modified `2026-12-29T14:22:39Z`. HF `main` is mutable, so this revision SHA plus the LFS SHA256 values is the exact release pin. Machine-readable copy: `research/model-forensics/inventory/hf-model-repo-metadata.json`.

Runtime/tool versions are in `research/model-forensics/inventory/runtime-versions.json`: Linux x86_64, 8 logical CPUs, Python 3.10.12, Rust 1.100.0, ffmpeg 4.4.2, Blood 0.0.26.

---

## 3. Artifact formats

### 3.1 `en-ru-uk.tzf`

Machine-readable inventory:

- `research/model-forensics/inventory/tzf-manifest.json`
- `research/model-forensics/inventory/tzf-tensors.csv`
- `research/model-forensics/inventory/tzf-module-summary.csv`
- `research/model-forensics/inventory/tzf-pieces.csv`

Observed format facts:

- magic `TZF3`;
- file size exactly equals parsed end offset: 38,257,705 bytes, zero trailing bytes;
- little-endian integer config, text config, tensor records, and SentencePiece pieces;
- 805 tensor records;
- 3,104 pieces;
- int4 tensors use low-nibble-first codes and group-64 f16 scales;
- int8 and mostly f32 metadata/bias/norm tensors are present;
- byte-identical reconstruction had already been demonstrated in the earlier reverse-pack, but this audit did not repack or alter weights.

### 3.2 `silero_vad.onnx`

Machine-readable inventory: `research/model-forensics/inventory/silero-onnx-inventory.json`.

Observed facts:

- ONNX IR version 8, ai.onnx opset 16, producer `silero`;
- inputs: audio `input`, recurrent `state [2,batch,128]`, scalar integer `sr`;
- outputs: speech probability and `stateN`;
- recursive inventory: 3 graphs, 163 nodes, 30 initializers, 545,282 initializer values, 2,181,128 initializer bytes;
- top-level graph contains an `If` on sample rate with 8 kHz and 16 kHz branches;
- Tiny feeds 16 kHz after wrapper resampling, so the 8 kHz branch is format evidence but not active runtime evidence.

No external ONNX Runtime/delegate is used by TinyASR. The tinyasr crate parses/executes the required ONNX operations itself.

### 3.3 `tinypar.tpar`

Machine-readable inventory: `research/model-forensics/inventory/tinypar-inventory.json`.

Observed facts:

- first bytes are padded ASCII `TPAR4\0\0\0`;
- bytes 8:12 are little-endian u32 JSON header length;
- JSON starts at byte 12 and binary payload follows it;
- header version 5, group size 64;
- runtime source documents a ~790 KB int4-g64 multilingual paragraph/line-break model with classes space/newline/blank line;
- constants: hash buckets 8192, embedding 64, d_model 160, 4 heads, FFN 320, 4 layers, max position 64.

---

## 4. End-to-end pipeline trace

Structured trace: `research/model-forensics/inventory/pipeline-map.json`  
Mermaid diagrams:

- `research/model-forensics/diagrams/pipeline.mmd`
- `research/model-forensics/diagrams/model-architecture.mmd`

Pipeline stages with exact source anchors:

1. **File validation/container decode** — `bridge/src/decode.rs:27-180`: extension whitelist, size/time/output caps, Symphonia decode, controlled argv-only ffmpeg fallback.
2. **File mono/downmix/resample** — `bridge/src/decode.rs:168-180`, `bridge/src/resample.rs:9-17,49-131`: averaged mono, streaming sinc resampling to 16 kHz.
3. **Microphone capture** — `bridge/src/live.rs:393-489`: cpal input, bounded channel, dropped chunks counted. Not hardware-validated on this VM.
4. **Live chunking/backpressure** — `bridge/src/live.rs:183-390`: mono/resample, 100 ms level events, bounded inference queue, cancellation/disconnect flush.
5. **Session framing** — `vendor/tinyasr/src/session.rs:23-45,171-187`: 640 samples = 40 ms frames.
6. **Silero VAD** — `vendor/tinyasr/src/session.rs:540-551`, `vendor/tinyasr/src/vad.rs`: 32 ms chunks and hysteresis. Tiny selected runtime thresholds `vad_on=0.08`, `vad_off=0.04` in current benchmarked pipeline; upstream defaults for this TZF3 are 0.5/0.35.
7. **Feature extraction** — `vendor/tinyasr/src/fbank.rs:1-4,12-15,32-130`: 25 ms povey window every 10 ms, FFT512, 80 mel bins 20-7600 Hz, DC removal, pre-emphasis 0.97, no dither, `snip_edges=false`.
8. **Frontend** — `vendor/tinyasr/src/model.rs:1845-1863,2673-2690`: Conv2dSubsampling + ConvNeXt, then language vector addition.
9. **Streaming Zipformer pass** — `vendor/tinyasr/src/model.rs:2532-2695`: recurrent attention/convolution/decoder state.
10. **Greedy first pass** — `vendor/tinyasr/src/model.rs:2368-2404,2673-2695`.
11. **Full context second/file pass** — `vendor/tinyasr/src/model.rs:2408-2449`, `vendor/tinyasr/src/file.rs:330-343`, `vendor/tinyasr/src/session.rs:613-624`.
12. **Language constrained vocabulary** — `vendor/tinyasr/src/model.rs:1696-1748`.
13. **End-of-turn** — `vendor/tinyasr/src/session.rs:552-602`, `vendor/tinyasr/src/model.rs:2452-2463`.
14. **Token-to-text/timestamps/postprocessing** — `vendor/tinyasr/src/text.rs:28-49,167-315`.
15. **tinypar paragraphing** — `vendor/tinyasr/src/session.rs:214-220`, `vendor/tinyasr/src/file.rs:45-47`.
16. **Bridge JSON IPC** — `bridge/src/transcribe.rs`, `bridge/src/live.rs`, `bridge/src/protocol.rs`.
17. **Native Blood UI** — `app.blood`, `transcript.blood`; UI receives words/events but does not implement ASR math.

### Streaming cadence correction

There is a real source documentation mismatch:

- `vendor/tinyasr/src/model.rs:1-8` says streaming uses 32-frame chunks at 50 Hz / 64 feature frames / 640 ms.
- For this artifact `cfg chunk=16`; executable code uses `step = 2 * chunk = 32` feature frames and `window = 2 * chunk + 13 = 45` feature frames.

Therefore, for `en-ru-uk.tzf`:

| quantity | exact value |
|---|---:|
| feature window per chunk | 45 x 10 ms = 450 ms |
| feature advance per step | 32 x 10 ms = 320 ms |
| frontend/encoder-input rows per step | 16 rows at 50 Hz |
| final encoder output frames per step | 8 rows at 25 Hz |
| output audio time per step | 320 ms |

The executable control flow is the evidence used here. This mismatch is a finding, not something silently harmonized.

---

## 5. Architecture inventory

Machine-readable summary: `research/model-forensics/inventory/architecture-forensics.json`.

### 5.1 Runtime config

```text
shared=32
lang_size=1024
n_langs=3
vocab=3104
pos_dim=48
decoder_dim=512
joiner_dim=512
context=2
blank=0
left_context=128
chunk=16

encoder layers:       2,2,3,3,3,2
encoder dims:         192,256,384,512,384,256
downsampling factors: 1,2,4,8,4,2
feedforward dims:     512,768,1024,1536,1024,768
attention heads:      4,4,4,8,4,4
query head dim:       32
value head dim:       12
pos head dim:         4
cnn kernel:           31,31,15,15,15,31
```

The training recipe copy confirms `causal=1`, `use-transducer=1`, `use-ctc=0`, TDT durations `0,1,2,3,4`, context size 2, LSTM hidden 512, and chunk/left-context training schedules. It is recipe evidence, not proof of the unpublished exact training run.

### 5.2 Feature/frontend rates and receptive field

Rates:

| stage | rate |
|---|---:|
| input PCM | 16 kHz mono f32 |
| log-mel frames | 100 Hz |
| frontend output | 50 Hz |
| final encoder output | 25 Hz = 40 ms/frame |

Frontend formula in training reference: `T -> (T - 7) // 2`. The final Zipformer hierarchy then halves output rate again, producing 25 Hz output frames.

Derived fixed frontend receptive field:

- three 3x3 temporal convolutions before subsampling span 9 input feature-frame positions;
- one 7x7 ConvNeXt temporal kernel adds three frontend rows on each side, equivalent to six input feature positions each way;
- union: 21 input feature-frame positions;
- at 10 ms hop, centers span 200 ms and 25 ms analysis windows cover approximately 225 ms.

This is **only** the fixed frontend receptive field. Full-context attention can see the entire finished segment; streaming attention uses bounded state. Therefore there is no single fixed end-to-end receptive field.

### 5.3 Encoder

Every Zipformer layer contains two self-attention branches, attention-weight modules, three feed-forward modules, nonlinear attention, two convolution modules, norm, and bypass scales. Tensor-level submodule byte/parameter counts are in `tzf-module-summary.csv`.

Top-level byte distribution:

| group | values | stored bytes | dominant storage |
|---|---:|---:|---|
| encoder stack 3 | 22,877,227 | 12,553,900 | int4 |
| encoder stack 2 | 11,754,487 | 6,538,732 | int4 |
| encoder stack 4 | 11,754,487 | 6,538,732 | int4 |
| decoder | 3,956,737 | 4,001,924 | int8 |
| encoder stack 1 | 3,906,660 | 2,187,408 | int4 |
| encoder stack 5 | 3,906,660 | 2,187,408 | int4 |
| joiner | 2,120,229 | 2,149,160 | int8 |
| encoder stack 0 | 2,118,978 | 1,218,200 | int4 |
| encoder_embed | 611,953 | 619,532 | int8 |
| eou_head | 250,082 | 171,092 | mostly int4 |
| lang_embed | 3,072 | 1,632 | int4 |

### 5.4 Decoder/joiner/TDT

Exact tensor facts:

- `decoder.embedding.weight [3104,512]` int8;
- context size 2;
- grouped convolutional stateless decoder;
- optional LSTM over token history, hidden 512;
- measured scalar LSTM gate `0.15478265` in prior reverse evidence;
- joiner projection dimension 512;
- `joiner.output_linear.weight [3104,512]` int8;
- `joiner.duration_linear.weight [5,512]` int8;
- TDT durations `0,1,2,3,4` output frames.

The model is a transducer/TDT system at inference. It is not decoded as CTC. `use-ctc=0` appears in the copied training recipe. No external n-gram or neural LM is part of runtime decoding.

### 5.5 Language conditioning

`lang_embed.weight` actual shape is `[16,192]`. Only the first three 192-value rows are used for en/ru/uk because `n_langs=3` and first encoder width is 192. The selected language vector is added to frontend encoder input rows. There is no direct decoder language vector in this TZF3 artifact.

### 5.6 End-of-turn head

Present tensors include:

- `eou_head.pos [50,192]`;
- encoder projection toward 192;
- attention pooling;
- decoder projection toward 96;
- MLP from concatenated 480 features to one probability.

The head uses up to the last 50 encoder frames and decoder state after text tokens. Runtime treats probability above threshold as evidence that the speaker finished; timing/hysteresis lives in `session.rs`.

---

## 6. Quantization, memory, loading, SIMD, threading, hotspots

### 6.1 Quantization/storage

Aggregate inventory:

| metric | value |
|---|---:|
| tensor values | 63,260,574 |
| stored tensor bytes | 38,167,728 |
| float32-equivalent bytes | 253,042,296 |
| storage ratio vs f32 | 0.150835 |
| int4 values | 56,391,808 |
| int8 values | 6,679,496 |
| f32 values | 189,270 |

Runtime load rearranges integer weights into kernel-friendly panels and quantizes activations per row/group at inference time. This is a layout/runtime execution detail, not a change to model weight values.

### 6.2 Load and RSS evidence

Machine-readable evidence: `research/model-forensics/results/runtime-profile.json`.

Measurement setup: bridge process, SHA256 verification enabled, `threads=4`, Linux VM. “Cold” is best-effort `POSIX_FADV_DONTNEED` page-cache eviction, not cold boot.

| measurement | n | mean | p50 | p95 |
|---|---:|---:|---:|---:|
| cold-ish load request→loaded | 3 | 0.485 s | 0.534 s | 0.556 s |
| warm load request→loaded | 5 | 0.472 s | 0.503 s | 0.566 s |
| warm RSS after load | 5 | 59,869 KiB | 59,856 KiB | 59,930 KiB |

Cold and warm are nearly identical here. That does **not** prove no disk effect; it means compute/decode/repack and measurement noise dominate this small artifact on this VM, and page-cache eviction is only best-effort.

For a 30.582 s FLAC fixture:

- bridge done elapsed 1.110 s;
- realtime factor 27.54x;
- coarse process CPU estimate 2.31 CPU-s / about 206% of one core during wall time;
- peak sampled RSS 84,320 KiB;
- max sampled threads 6.

These are coarse process metrics, not per-op model profiling.

### 6.3 SIMD/backend/threading

Machine-readable static evidence: `research/model-forensics/inventory/static-runtime-analysis.json`.

Facts:

- TinyASR does not use a backend delegate such as CoreML/NNAPI/ONNXRuntime for the ASR model.
- Integer kernels have runtime-dispatched paths for x86 AVX/AVX2/AVX-512/VNNI, aarch64 NEON/dotprod/i8mm, wasm SIMD, scalar/f32 fallback.
- The Linux release binary contains static runtime-dispatch code: objdump counted `vpdpbusd` 340, `vpmaddubsw` 212, zmm register references 11,261, ymm references 48,779. Static presence is not proof of execution.
- The audit host CPU exposes `avx`, `avx2`, `fma`, `sse4_2`, but not AVX-512/VNNI flags.
- perf symbols on this host are `avx2`/`avx` paths, consistent with host CPU flags.
- Threading is deterministic parallel-for inside tinyasr. `par.rs` documents same numerical results independent of thread count. Small work below `MIN_WORK` stays serial; built-in workers spin briefly then sleep.
- Tiny bridge default is 4 threads. Perf/thread pool overhead is visible because file decoding batches enough work to use multiple workers.

### 6.4 perf hotspots

Raw reports:

- `research/model-forensics/results/tiny-bridge-perf-report.txt`
- `research/model-forensics/results/tiny-bridge-perf-report-demangled.txt`
- grouped analysis: `research/model-forensics/results/perf-hotspots.json`

Grouped flat samples over a 305.82 s concatenated synthetic FLAC run:

| bucket | grouped percent |
|---|---:|
| integer GEMM/dequant kernels | 53.36% |
| thread pool synchronization/spin/wait | 19.16% |
| encoder/frontend nonlinearities and convolution taps | 9.70% |
| decoder/joiner/TDT search | 2.12% |
| checksum/model load | 1.13% |
| feature extraction/VAD | 0.67% |
| tinypar paragraphing | 0.28% |

Caveats:

- perf could not resolve kernel symbols because of kernel restrictions; userspace Rust symbols were available because the release binary is not stripped;
- grouping is heuristic but every mapped row is preserved in JSON;
- the sampled workload is file-mode beam=4 synthetic speech, not live microphone;
- ffmpeg decode is not in the profile because FLAC decode is done inside the bridge process, but resampling/container operations are not separated by a per-stage profiler.

Interpretation: integer matrix multiplication/dequantization dominates. SIMD width alone is not the only opportunity: synchronization/spin/wait and parallel task granularity are material in this workload. Claims about cache/batching improvements require separate experiments; they are not proven by this audit.

---

## 7. Tokenization and decoder constraints

Machine-readable artifacts:

- `research/model-forensics/results/tokenizer-probes.json`
- `research/model-forensics/inventory/decoder-constraints.json`
- `research/model-forensics/inventory/tzf-pieces.csv`

### 7.1 Vocabulary layout

```text
0..31        shared
32..1055     English, 1024 pieces
1056..2079   Russian, 1024 pieces
2080..3103   Ukrainian, 1024 pieces
```

For Russian recognition, emitted ids are constrained to shared + English + Russian. This is intentional code-switch support. Ukrainian-owned characters/pieces are not available in Russian mode. The model does not perform runtime language identification inside recognition; the host chooses exactly one language.

Tokenizer inventory statistics:

| block | pieces | cyrillic-containing | latin-containing | digit-containing | pieces containing ё | uppercase-containing |
|---|---:|---:|---:|---:|---:|---:|
| shared | 32 | 0 | 12 | 9 | 0 | 0 |
| en | 1024 | 0 | 1013 | 10 | 0 | 100 |
| ru | 1024 | 1002 | 11 | 10 | 14 | 103 |
| uk | 1024 | 1002 | 11 | 10 | 0 | 116 |

No Russian piece exactly matches high-value complete terms such as `миллион`, `миллиард`, `рубл`, `процент`, `двадцать`, `четыреста`, `тысяч`, `ChatGPT`, `Telegram`, `WiFi`, or `Wi-Fi`. They are fragmented.

### 7.2 Probe findings

Selected exact segmentation results, all reproducible in `tokenizer-probes.json`:

| category | tokens | chars/piece | one-char fraction | unknown ids | observation |
|---|---:|---:|---:|---:|---|
| normal | 29 | 2.21 | 44.8% | 0 | even simple Russian is highly fragmented |
| yo_ye | 26 | 2.16 | 50.0% | 0 | `Ё/ё` exists but often as single/small pieces |
| digits_money words | 35 | 2.14 | 34.3% | 0 | long number words fragment heavily |
| digits_compact | 45 | 1.46 | 71.1% | 0 | compact digits are mostly one digit/piece |
| decimal_percent | 38 | 1.78 | 50.0% | 0 | punctuation and digit fragments dominate |
| proper_names | 43 | 1.85 | 41.9% | 0 | names fragment heavily |
| latin_brand | 30 | 2.00 | 50.0% | 0 | Latin runs use English pieces |
| code_switch | 29 | 2.48 | 41.4% | 0 | English block used for Latin phrases |
| acronyms | 33 | 1.55 | 81.8% | 0 | uppercase acronyms are mostly single letters |
| unicode | 32 | 1.90 | 43.8% | 2 | curly apostrophe path produces `<unk>` positions |
| control_chars | 39 | 1.95 | 43.8% | 3 | soft hyphen/emoji/control-like input produces `<unk>` positions |
| uppercase | 36 | 1.17 | 96.9% | 0 | all-caps Russian becomes almost one character per piece |

Important mechanism: in v5 tokenizer logic, pure Latin runs inside Russian text are routed through the English SentencePiece block; mixed-script words are split into script runs. This explains why `WiFi`, `ChatGPT`, `deploy`, and acronyms do not behave like Cyrillic words.

### 7.3 Decoder constraints

Exact constraints:

- blank id 0;
- `<sos/eos>` piece id 1 exists in vocabulary, but decoding uses transducer blank/context mechanics rather than a CTC blank/pad/EOS pipeline;
- EOU token id 12 is filtered out of visible text;
- token records contain id, 25 Hz frame, and log probability;
- beam default 4; beam=1 is greedy;
- TDT search branches over token and duration;
- durations are 0-4 output frames = 0-160 ms;
- maximum consecutive zero-duration symbols per frame is 5 in implementation;
- equal-token hypotheses are merged by log-add;
- hotword biasing is shallow fusion, not an external LM.

Timestamp construction groups SentencePiece pieces at `▁` boundaries. `text.rs` compensates a measured transducer emission lag of 0.32 s, trims/joins using VAD and then applies capitalization/punctuation logic. Word timestamps are therefore model-output alignment plus heuristic compensation, not frame-accurate forced alignment.

### 7.4 Hotwords/context biasing

Upstream mechanism:

- compile explicit phrases into an Aho-Corasick automaton over BPE token ids;
- maximum 32 extracted phrases;
- explicit phrases accepted only when encoded into 1..12 valid tokens;
- original/lowercase/title-case variants are inserted;
- default upstream bonus is 1.3;
- partial matches are refunded on failure fallback;
- Tiny benchmark evidence selected score 3.0 for the tested edge corpus.

Measured Tiny edge hotword subset result: WER 14.4078% with score 3.0 vs 21.8355% control, paired CI95 improvement 5.627-9.336 pp, with no worse rows in that subset. This does not prove universal safety; it is an isolated runtime-context result.

### 7.5 Confidence exposure blocker

`Token.logp` exists inside upstream model code, but current Tiny bridge JSON `Word` events do not expose confidence. Producing user-facing confidence therefore requires a bridge/protocol/application change. That is outside this audit because code changes required explicit approval.

---

## 8. Published training evidence and distribution-shift gaps

Machine-readable evidence: `research/model-forensics/inventory/training-corpus-evidence.json`.

Public model card facts:

- model license field Apache-2.0;
- quantized int4 Zipformer models around 30-38 MiB;
- streaming first pass plus full-context second pass;
- punctuation/capitalization/timestamps/tinypar/Silero/EOU features;
- published Russian FLEURS WER/CER `5.1 / 1.4`;
- published Russian Common Voice 17 WER/CER `7.6 / 2.1`.

These published numbers must not be compared directly with Tiny local numbers unless audio, normalization, split, and decoding settings match exactly.

Training recipe facts available publicly:

- mono 16 kHz training input expectation;
- transcripts preserve capitalization/punctuation;
- max duration 30.5 s in v5 preprocessing;
- TDT durations `0,1,2,3,4`;
- chunk schedule `16,32,64,-1`;
- left-context schedule `64,128,256,-1`;
- `enable-musan` is `0` in the copied recipe JSON;
- optional speed perturbation exists only through `V9_SPEED` environment;
- optional reverberation exists only through `V9_RIR` environment;
- training scripts are examples for user-provided data, not a public training corpus manifest.

Unknowns that remain unknown:

- exact Russian corpus names/hours;
- speaker/domain/accent distribution;
- train/dev/test split construction and deduplication against benchmark sets;
- synthetic TTS/noise/far-field/telephony proportions;
- exact digit/money/name/code-switch normalization policy;
- whisper or quiet speech representation;
- original training-data consent/license manifest.

Distribution-shift implications:

1. Public metrics cover read/donated benchmark speech, not necessarily rapid conversational Russian.
2. Quiet/whisper behavior cannot be explained as proven training-data absence because the corpus is unpublished.
3. Tokenizer fragmentation means digit/name/acronym errors can arise before acoustics; entity errors are not purely acoustic evidence.
4. Silent articulation is outside audio ASR entirely and requires non-audio sensors/visual data.

---

## 9. Reproducible benchmark evidence

Machine-readable aggregate: `research/model-forensics/results/benchmark-evidence.json`.

### 9.1 Data legality and labeling

Natural public speech:

- Google FLEURS validation, en/ru/uk, 1075 rows total;
- license CC-BY-SA-4.0;
- audio is downloaded to external cache and not vendored;
- per-file SHA256 values are present in raw result rows.

Synthetic speech:

- fictional Tiny scripts;
- Piper Dmitri voice, pinned local voice hashes;
- generation manifests include per-file SHA256;
- no private speech, real user voice, music, or proprietary audio;
- quiet rows are gain-reduced ordinary synthetic speech and are explicitly not human whisper;
- fast/slow rows are digital tempo perturbations and are explicitly not naturally fast/slow human speech.

### 9.2 Core measured quality

| corpus | rows | WER | CER | digit exact | digit content | proper-name exact | first/last deletion | evidence |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| FLEURS validation all | 1075 | 7.7770% | 3.0389% | 83.7736% | — | — | 17 / 0 | `benchmark/results/fleurs-validation-beam4-*` |
| FLEURS validation RU | 356 | 5.9917% | 2.1196% | 86.5854% | — | — | 6 / 0 | same |
| synthetic robustness file dev | 110 | 14.7309% CI95 [12.2165,17.6549] | 6.1296% | 100% | 96.8182% | 43.5065% | 0 / 0 | `robustness-file-dev-*` |
| synthetic robustness file heldout | 66 speech | 23.0723% CI95 [18.6051,27.6082] | 13.5963% | 44.4444% | 97.5758% | 18.1818% | 0 / 0 | `robustness-file-heldout-*` |

The low exact-digit metric in heldout is largely formatting/grouping (`8 900...` vs contiguous digits); that is why digit-content accuracy is reported separately. Proper names remain weak without hotwords.

Non-speech controls:

- 30 s digital silence and 30 s white noise produced empty hypotheses in committed robustness evidence;
- stress artifact `benchmark/results/bridge-stress-final.json` passes 16/16;
- this is not a claim about all real-world acoustic noise.

### 9.3 Controlled tempo matrix

New audit artifact:

- generator `research/model-forensics/scripts/generate_tempo_matrix.py`;
- committed manifest/provenance `tempo-corpus-manifest.jsonl`, `tempo-corpus-provenance.json`;
- manifest SHA256 `451d69bc4f489a9947dcd0aec99d1a50c24ce5d9bc9b03fe03e49728e0656f76`;
- 80 rows = 16 scripts x clean/slow85/slow70/fast115/fast160;
- results `tempo-file-results.jsonl`, analysis `tempo-variant-analysis.json`.

| variant | pooled WER | row-WER mean CI95 | digit exact | proper-name exact | RTF p50 |
|---|---:|---:|---:|---:|---:|
| clean16k | 18.8940% | [10.8559,25.4973]% | 72.2222% | 47.3684% | 31.96x |
| slow85 | 20.2765% | [13.3964,28.1024]% | 72.2222% | 52.6316% | 43.96x |
| slow70 | 18.8940% | [12.3864,26.5755]% | 72.2222% | 42.1053% | 57.91x |
| fast115 | 20.2765% | [13.7992,28.5345]% | 72.2222% | 52.6316% | 30.15x |
| fast160 | 27.1889% | [18.0872,40.0027]% | 72.2222% | 36.8421% | 25.87x |

Paired same-script row-WER delta vs clean:

| comparison | mean delta | CI95 | interpretation |
|---|---:|---:|---|
| fast115 - clean | +3.184 pp | [-2.733,+9.980] pp | not statistically significant at n=16 |
| fast160 - clean | +10.573 pp | [+3.544,+20.053] pp | significant degradation |
| slow85 - clean | +2.649 pp | [-2.093,+9.251] pp | not significant |
| slow70 - clean | +1.476 pp | [-4.221,+8.170] pp | not significant |

The exact pooled WER equality of slow70 and clean is an aggregation coincidence over this small corpus, not evidence of identical output. Use paired row analysis and raw rows.

### 9.4 Latency/partial/final

Injected realtime evidence is explicitly not microphone evidence:

| split | TTFP p50/p95 | post-input final p50/p95 | evidence |
|---|---:|---:|---|
| robustness dev | 0.836 / 1.104 s | 0.347 / 0.750 s | `robustness-live-dev-summary.json` |
| robustness heldout speech | 0.631 / 0.772 s | 0.380 / 0.508 s | `robustness-live-heldout-summary.json` |

Partial/replace metrics exist in those summaries. Current committed evidence had zero replace events in these short rows, so streaming correction behavior is only partially covered; long/conversational correction coverage remains limited.

### 9.5 Noise/clipping/codec/resampling

Controlled degradation evidence is in `benchmark/results/degradation-*` and paired `compare-degradation-*` files:

- clean, clipping, echo, Opus 16k;
- controlled degradations, not natural acoustic noise;
- robustness corpus also covers two additive synthetic white-noise levels and 8/24/44.1 kHz container/resampling variants.

Noise level labels are approximate synthetic generation parameters, not calibrated real-world SNR measurements.

### 9.6 Long stream/resource soak

Existing committed evidence:

- 30/60 minute file benchmark summaries in `benchmark/results/long30-summary.json` and `long60-two-pass-summary.json`;
- 30-minute realtime injected desktop+bridge soak, not microphone: 1805 s audio in 1808.9 s wall, active CPU p50/p95 119.459/150.037%, peak RSS 296,892 KiB;
- current-head 3-minute dense compact-panel profile: active CPU p50/p95 138.97/201.49%, peak RSS 327,264 KiB.

These measurements include wrapper/UI where labeled. They must not be interpreted as pure model memory requirements.

### 9.7 Isolated preprocessing/decoder variants

No weights were changed. Existing paired evidence:

| comparison | paired rows | WER delta candidate-baseline | CI95 | decision/evidence |
|---|---:|---:|---:|---|
| beam1 vs beam4 | 720 | +0.911 pp | [+0.383,+1.471] pp | beam1 worse but faster |
| beam8 vs beam4 | 720 | -0.112 pp | [-0.327,+0.081] pp | not significant; beam8 slower |
| fixed VAD 0.08/0.04 vs baseline | 432 | -0.530 pp | [-0.938,-0.145] pp | selected |
| dynamic VAD vs baseline | 432 | -0.507 pp | [-0.915,-0.125] pp | significant vs old baseline but not selected over fixed by prior evidence |
| bounded gain vs off | 432 | +0.164 pp | [-0.253,+0.579] pp | rejected |
| hotword score 3.0 vs control | 216 | -7.428 pp | [-9.336,-5.627] pp | strong subset improvement, zero worse rows there |

---

## 10. Reference Russian ASR comparison

A reference comparison was feasible and was run against Vosk:

- engine: `vosk-model-small-ru-0.22` through Python `vosk==0.3.45`;
- model zip SHA256 `961d5ff98a17f4aa6de69864d0aa71fa5bac682301d2b5d17a3f24c5c99a46d4`;
- license Apache-2.0 according to the upstream model table;
- external cache only, not vendored;
- script `research/model-forensics/scripts/run_vosk_reference.py`;
- outputs `vosk-tempo-results.jsonl`, `vosk-tempo-summary.json`.

On the same 80-row controlled tempo corpus with identical lowercase/yo-folded/punctuation-stripped lexical normalization:

| engine | pooled WER | mean CER | RTF p50 |
|---|---:|---:|---:|
| TinyASR en-ru-uk | 18.88-27.19% depending on tempo variant; 21.50% overall benchmark summary | about 9.89% overall benchmark summary | 33.58x p50 overall |
| Vosk small RU 0.22 | 54.47% pooled overall | 44.76% mean | 6.44x p50 |

Caveat: this is **not** a semantic inverse-text-normalization comparison. Vosk often spells numbers as words while references/Tiny may contain digits. The comparison is still useful as a same-corpus lexical baseline, but it must not be represented as a definitive product-quality ranking. Vosk's README reports its own test-set WERs (for example 11.79 Golos crowd, 22.71 OpenSTT audiobooks); those are different datasets and are not comparable to the synthetic corpus.

---

## 11. Model limitations vs wrapper limitations

### More likely model/tokenizer limitations

Evidence-backed:

1. **Proper names without context** — weak exact phrase accuracy in heldout despite correct first/last word boundaries; tokenizer fragmentation makes names costly, but acoustics may also contribute.
2. **Digits/numbers formatting** — compact digits fragment heavily; exact digit formatting is inconsistent even when digit content is mostly correct.
3. **Acronyms/uppercase** — near-single-character segmentation and mixed English/Russian blocks create many emission steps.
4. **Very fast synthetic speech** — significant degradation at 1.60x digital tempo.
5. **Ukrainian-only characters in Russian mode** — impossible by explicit output-id filtering; this is a constraint, not an acoustic failure.
6. **TDT duration-0 rarity** — prior reverse traces showed duration 0 is rarely selected; because fragmented words require multiple emissions, very fast subword sequences are structurally difficult. This is a hypothesis supported by trace behavior, not a proven sole cause.

### Wrapper/runtime-controlled factors

1. VAD thresholds/hysteresis and chunk cadence.
2. Resampling quality and input gain policy.
3. Beam width and full-context redecode cadence.
4. Hotword extraction/score and per-session phrase list.
5. Timestamp export monotonicity and newline pseudo-word handling.
6. Whether token confidence is exposed at all.
7. UI/file/microphone resource overhead, queueing, cancellation, and device errors.

### Shared/unclear

- noise/codec/echo errors: model robustness and input preprocessing both matter;
- quiet speech: VAD threshold/gain can expose or hide speech, but the acoustic model still determines recognition;
- long-stream degradation: memory/state resets, segmentation, and acoustic duration shifts interact.

---

## 12. Fast speech, whisper, silent articulation requirements

### Fast speech

Audio-only adaptation is plausible, but requires real licensed conversational/fast Russian speech. Digital tempo perturbation is useful as a controlled stress test but is not a substitute for natural fast speech because coarticulation, reductions, breath, pauses, and speaker behavior differ.

Minimum data/design requirements for future adaptation:

- licensed/consented natural fast conversational Russian corpus;
- speaker-independent train/dev/heldout splits;
- exact transcripts with numbers/names/code-switch annotation;
- stratified tempo measured objectively, not self-reported;
- augmentation only after baseline natural-data measurement;
- paired WER/CER/entity/latency evaluation and rollback criteria.

### Whisper

No human whisper claim is made. Gain-reduced ordinary speech is not whisper: whisper changes glottal excitation, spectral structure, consonant noise, prosody, and often microphone behavior.

Future requirements:

- licensed or explicit-consent whispered Russian speech;
- paired normal/whisper transcripts and speaker metadata where legal;
- separate quiet-normal vs true-whisper buckets;
- noise-aware recording protocol;
- no use of private or secretly recorded speech.

### Silent articulation

Silent articulation cannot be solved by this audio-only ASR model. It requires a separate sensing modality and dataset, for example lip video, ultrasound tongue imaging, EMG, or other articulatory sensors. TinyASR weights do not contain visual/sensor inputs. Treat this as a separate multimodal research project, not a pipeline tweak.

---

## 13. P0-P3 findings matrix

Severity legend:

- **P0** — correctness/security/data-loss or impossible core function;
- **P1** — material quality/reliability limitation with reproducible evidence;
- **P2** — important observability/evaluation or moderate limitation;
- **P3** — documentation/optimization/research improvement.

| severity | finding | evidence | model/wrapper | status / next action |
|---|---|---|---|---|
| P0 | none confirmed in audit scope | — | — | — |
| P1 | human whisper cannot be claimed or evaluated | no licensed/consented whisper corpus available | data/model evaluation | BLOCKED; acquire licensed/consented corpus |
| P1 | accent-labelled Russian cannot be evaluated | no locally available licensed corpus with reliable accent labels | data/model evaluation | BLOCKED; source legal corpus |
| P1 | proper-name exactness weak without hotwords | heldout proper-name exact 18.1818% | mostly model/tokenizer; wrapper can bias | improve hotword UX/evaluation; adaptation roadmap |
| P1 | digit formatting/entity reliability weak despite high digit-content accuracy | heldout exact digit 44.4444%, content 97.5758%; tokenizer fragmentation | model/tokenizer + normalization policy | evaluate ITN/postprocessing separately before changing anything |
| P1 | 1.60x synthetic tempo significantly degrades WER | paired +10.573 pp CI95 [+3.544,+20.053] | model/data distribution | collect natural fast speech; do not tune on tempo artifacts alone |
| P1 | exact original training corpus/augmentation is unpublished | training evidence JSON | provenance/evaluation | cannot attribute root causes; treat as unknown |
| P2 | token confidence exists internally but is not exposed through bridge JSON | `Token.logp` vs bridge protocol | wrapper | ask before protocol/application change |
| P2 | streaming source comment contradicts artifact executable cadence | model.rs header 640 ms vs cfg/code 320 ms | upstream documentation | report upstream or patch docs upstream, not weights |
| P2 | all-caps/acronym input is extremely fragmented | tokenizer probes 81.8-96.9% one-char fraction | tokenizer/model | consider text normalization/hotword policy evaluation |
| P2 | Unicode absent characters become `<unk>` in tokenizer probes | tokenizer probes | tokenizer | define input normalization expectations |
| P2 | approximate synthetic white noise is not calibrated real SNR | corpus generation labels | evaluation | add calibrated noise measurement before noise-specific claims |
| P2 | current short live corpus had zero replace events, so streaming correction coverage is incomplete | live summaries | evaluation | create longer correction-prone injected corpus |
| P3 | integer GEMM/dequant dominates CPU | perf bucket 53.36% | runtime model execution | evaluate SIMD/task granularity/caching experiments |
| P3 | thread synchronization/spin/wait is material | perf bucket 19.16% | runtime threading | profile thread counts and task granularity; do not assume SIMD is sole fix |
| P3 | cold≈warm load on this VM | runtime profile | measurement limitation | use isolated cold boot/device storage test if exact startup matters |
| P3 | no per-op public profiling API | source inspection | observability | optional upstream instrumentation proposal |
| P3 | Tinypar format/layout now documented but not quality-audited deeply | tinypar inventory | auxiliary model | separate paragraphing benchmark needed |

---

## 14. Optimization assessment without changing weights

### Already measured

- beam1 is faster but significantly worse than beam4 on the earlier 720-row paired corpus;
- beam8 is slower and did not significantly improve WER;
- fixed VAD thresholds improved the edge file corpus;
- bounded gain was rejected;
- hotword score 3.0 improved the tested hotword subset.

### SIMD/INT8/FP16 assessment

1. The model is already int4/int8 at rest. Further quantization/repacking is prohibited by current scope and is not needed for the dominant measured problems.
2. On this AVX2 host, runtime already dispatches AVX2/AVX integer kernels. AVX-512/VNNI instructions exist in the binary but cannot execute on this CPU.
3. Because thread synchronization/spin/wait is about 19.16% of grouped samples, a naive “more SIMD” conclusion is incomplete. Measure thread-count scaling and task granularity first.
4. FP16 is not obviously attractive on this x86 host for integer GEMM-dominated inference; it would be a separate legal isolated experiment, not a weight change, and requires accuracy validation.
5. aarch64 NEON/dotprod/i8mm paths exist in source but cannot be validated on this x86 VM. No NEON performance claim is made.

### VAD cadence/caching/batching

- Fixed VAD `0.08/0.04` has measured edge-corpus benefit, but low thresholds can interact with noise; synthetic controls did not hallucinate, yet real-world noise is unproven.
- Full-context redecode cadence affects latency/CPU/quality tradeoff. This audit did not run a new cadence sweep.
- Batching multiple files could improve throughput but changes latency/memory and is a wrapper design decision, not a model fact.
- Streaming state is bounded by design; no evidence of unbounded model streaming state growth was found in source inspection.

---

## 15. Fine-tuning/distillation/adaptation roadmap

No training is authorized or performed now. The following is a roadmap only.

### 15.1 Data roadmap

| target | minimum data | licensing/consent requirement | notes |
|---|---|---|---|
| conversational/fast Russian | tens to hundreds of hours licensed/consented natural speech, speaker-disjoint splits | explicit license/consent, no private leaks | measure natural tempo/coarticulation; tempo augmentation secondary |
| whisper | hours of licensed/consented true whisper plus matched normal speech | explicit consent/license | never substitute gain-reduced normal speech |
| names/jargon/digits | domain transcript/audio pairs with entities annotated | license permitting adaptation | include negative controls to avoid hotword hallucination |
| accents | accent-labelled licensed/consented speech | demographic consent/privacy review | avoid treating accent as error; report subgroup metrics |
| noisy/mic conditions | licensed noise/impulse responses and real device captures | noise/data licenses | separate synthetic noise from real-world validation |
| silent articulation | separate visual/sensor corpus | explicit consent and biometric privacy review | not compatible with audio-only TinyASR |

Candidate public sources must be verified individually before use. Do not assume license compatibility from dataset popularity. Common Voice distribution/access terms changed and currently require separate credential/terms review; FLEURS is CC-BY-SA-4.0 and attribution obligations apply.

### 15.2 Adaptation options

Ordered by increasing risk:

1. **Runtime/context adaptation**: hotwords, domain lexicon constraints, punctuation/ITN postprocessing. No weight change. Fastest and safest, but limited for acoustics.
2. **Data-oriented evaluation first**: build legal natural fast/whisper/domain corpora and quantify whether errors are acoustic, tokenizer, or segmentation.
3. **Lightweight fine-tune from public float32 checkpoint**: only after explicit approval, exact license review, fixed dev/heldout, and baseline reproducibility. Use bf16 training example as starting point.
4. **Distillation**: use public float32 model or another license-compatible teacher to train a student; requires significant compute and careful evaluation.
5. **Architecture change**: separate research project; not justified by current evidence.

### 15.3 Compute estimates

These are rough planning estimates, not measured facts:

- small fine-tuning experiments on tens of hours: plausibly single high-end GPU-days depending on batch/sequence schedule;
- hundreds of hours or multiple sweeps: multi-GPU-days;
- full retraining/distillation: multi-GPU weeks scale;
- evaluation and data licensing/collection are likely larger bottlenecks than raw compute.

Do not purchase compute under current scope.

### 15.4 Acceptance gates for any future adaptation

- fixed untouched heldout before tuning;
- paired bootstrap CI;
- no regressions in normal speech, silence hallucination, first/last deletion, timestamp monotonicity, or latency beyond agreed budget;
- entity-specific exact/content metrics;
- subgroup buckets for fast/quiet/accent/code-switch;
- open raw artifacts, hashes, seeds, hyperparameters, licenses;
- rollback if critical buckets regress.

---

## 16. Reproduction commands

Run from repository root. Models must already exist in `models/`; audio corpora are external caches and are not vendored.

### Inventories

```bash
python3 research/model-forensics/scripts/build_model_inventory.py
python3 research/model-forensics/scripts/build_onnx_inventory.py
python3 research/model-forensics/scripts/static_runtime_analysis.py
```

### Tokenizer probes

```bash
python3 research/model-forensics/scripts/tokenizer_probes.py
```

### Runtime/profile

```bash
python3 research/model-forensics/scripts/profile_runtime.py \
  --perf --perf-audio /tmp/tiny-forensic-5min.flac
python3 research/model-forensics/scripts/analyze_perf_report.py
```

The 5 minute FLAC was a concatenation of the repository's synthetic Piper fixture. `perf` support depends on host `kernel.perf_event_paranoid`; the script temporarily lowers and restores it where permitted.

### Tempo corpus and benchmark

```bash
python3 research/model-forensics/scripts/generate_tempo_matrix.py
python3 scripts/benchmark_file.py /tmp/tiny-forensic-tempo-corpus/manifest.jsonl \
  --split all --out research/model-forensics/results/tempo-file \
  --beam 4 --vad-on 0.08 --vad-off 0.04
python3 research/model-forensics/scripts/summarize_tempo_variants.py
```

### Vosk reference

```bash
python3 -m pip install --user vosk==0.3.45
# download/extract vosk-model-small-ru-0.22 to /tmp/vosk-models/
python3 research/model-forensics/scripts/run_vosk_reference.py
```

### Aggregate evidence

```bash
python3 research/model-forensics/scripts/build_benchmark_evidence.py
```

---

## 17. Artifact index

### Machine-readable inventories

- `research/model-forensics/inventory/artifact-manifest.json`
- `research/model-forensics/inventory/hf-model-repo-metadata.json`
- `research/model-forensics/inventory/tzf-manifest.json`
- `research/model-forensics/inventory/tzf-tensors.csv`
- `research/model-forensics/inventory/tzf-module-summary.csv`
- `research/model-forensics/inventory/tzf-pieces.csv`
- `research/model-forensics/inventory/silero-onnx-inventory.json`
- `research/model-forensics/inventory/tinypar-inventory.json`
- `research/model-forensics/inventory/runtime-versions.json`
- `research/model-forensics/inventory/pipeline-map.json`
- `research/model-forensics/inventory/architecture-forensics.json`
- `research/model-forensics/inventory/decoder-constraints.json`
- `research/model-forensics/inventory/training-corpus-evidence.json`
- `research/model-forensics/inventory/static-runtime-analysis.json`

### Results/raw evidence

- `research/model-forensics/results/tokenizer-probes.json`
- `research/model-forensics/results/runtime-profile.json`
- `research/model-forensics/results/tiny-bridge-perf-report.txt`
- `research/model-forensics/results/tiny-bridge-perf-report-demangled.txt`
- `research/model-forensics/results/perf-hotspots.json`
- `research/model-forensics/results/tempo-corpus-manifest.jsonl`
- `research/model-forensics/results/tempo-corpus-manifest.sha256`
- `research/model-forensics/results/tempo-corpus-provenance.json`
- `research/model-forensics/results/tempo-file-results.jsonl`
- `research/model-forensics/results/tempo-file-summary.json`
- `research/model-forensics/results/tempo-variant-analysis.json`
- `research/model-forensics/results/vosk-tempo-results.jsonl`
- `research/model-forensics/results/vosk-tempo-summary.json`
- `research/model-forensics/results/benchmark-evidence.json`

### Scripts

- `research/model-forensics/scripts/build_model_inventory.py`
- `research/model-forensics/scripts/build_onnx_inventory.py`
- `research/model-forensics/scripts/static_runtime_analysis.py`
- `research/model-forensics/scripts/profile_runtime.py`
- `research/model-forensics/scripts/analyze_perf_report.py`
- `research/model-forensics/scripts/tokenizer_probes.py`
- `research/model-forensics/scripts/generate_tempo_matrix.py`
- `research/model-forensics/scripts/summarize_tempo_variants.py`
- `research/model-forensics/scripts/run_vosk_reference.py`
- `research/model-forensics/scripts/build_benchmark_evidence.py`

### License notes

- `research/model-forensics/DATA_LICENSES.md`

### Prior deep reverse evidence retained

- `research/tinyasr-reverse/docs/REVERSE_RU.md`
- `research/tinyasr-reverse/scripts/tzf.py`
- `research/tinyasr-reverse/reference/train/support/v5tok.py`
- `research/tinyasr-reverse/reference/hf-README.md`
- `research/tinyasr-reverse/reference/hf-manifest.json`

---

## 18. Explicit non-claims

- No real microphone/hardware permission/hot-unplug validation is claimed.
- No macOS manual GUI/microphone or Windows runtime validation is claimed.
- No human whisper evaluation is claimed.
- No accent evaluation is claimed.
- No claim that synthetic tempo/noise equals natural speech/noise.
- No proprietary training-data composition is claimed.
- No training/fine-tuning/QAT/weight modification was performed.
- No cloud/paid compute was used.
