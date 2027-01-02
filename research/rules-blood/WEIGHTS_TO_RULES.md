# TinyASR weights-to-rules / Pure Blood proof-of-concept

Дата измерений: 2026-12-30. Ветка/PR: существующий Tiny PR #1, база этапа `9566acd493753692fe70c6d21a859dc5cde16934`. Этот каталог изолирован от проверенного нейросетевого пути: веса, bridge и модель не изменялись.

## 1. Что именно построено

`research/rules-blood` теперь содержит исполняемый offline proof-of-concept распознавания ограниченного русского лексикона на чистом Blood:

- вход: mono PCM16 WAV 16 kHz или raw s16le `.pcm`;
- CLI: `recognize`, `batch`, `stream`, `batch-stream`, `inspect-tzf`, `deps`;
- streaming simulation: chunks 10/20/40 ms, energy/VAD gate, partials, stable, final, unknown/reject;
- runtime не вызывает TinyASR, Python, Rust ASR, ONNX, ML/LLM runtime, сеть или внешние model files;
- machine-readable rules artifacts:
  - `artifacts/rules-c-dtw.json`, SHA256 `3130e6a965c5541acd0576812d341bd3ba5b1d66b9d9386ae4501d5bdc727782`, 797,205 bytes;
  - `artifacts/rules-b-tree.json`, SHA256 `38a5f2481c1381aaad166e74970327520668e06ec94ff78104edf1236de41627`, 20,748 bytes;
  - `artifacts/rules-generation-provenance.json`, machine-readable script/input/license/output hashes and the explicit boundary that runtime DTW/tree artifacts are speech-derived while tensor-derived joiner inequalities remain analysis-only;
- test binary used for measurements: SHA256 `123adc531ba80241d7e4a91fdc24a0cd1881d581def5df45cfa5c7bf48afddcf`, 391,352 bytes; a repeated local `blood build` produced the identical SHA256; `ldd` shows only libc/loader/vdso.

Explicit dependency-surface output:

```json
{"type":"deps","ml_runtime":false,"llm":false,"onnx":false,"rust_asr":false,"python_asr":false,"network":false,"teacher_runtime":false,"requires_model_files":false}
```

Interface smoke evidence is in `results/rules-interface-smoke.json`: raw `.pcm` recognition returns `backward/назад` accepted, and chunk sizes 10/20/40 ms each reach stable+final; 10/20 ms produce identical timestamps on the smoke file, 40 ms quantizes stable 20 ms later as expected.

Важно: это не open-vocabulary ASR и не доказательство эквивалентности TinyASR. Это limited-vocabulary Russian command recognizer с 35 классами, построенный из явных акустических правил и лицензированной речи. TinyASR использовался только для offline анализа весов и как teacher/benchmark baseline.

## 2. Полная карта TinyASR/TZF3 и извлекаемость весов

Machine-readable полная карта всех 805 tensors: `inventory/tensor-operation-map.json` и `.csv`. Поля: tensor, module, operation, purpose, symbolic extractability, source evidence, raw/scale offsets. Diagrams: `diagrams/tinyasr-weight-extraction-boundary.mmd` и `diagrams/rules-runtime-pipeline.mmd`.

Классы извлекаемости:

| class | tensors | вывод |
|---|---:|---|
| `neural_hidden` | 416 | dense/nonlinear hidden computation; не является самостоятельными symbolic rules |
| `latent_temporal_kernel` | 270 | точные temporal kernels, но каналы latent, не фонемы/слова |
| `numeric_scalar_rule` | 56 | точные scalars/mixtures; полезны как numeric evidence, не акустическая модель |
| `normalization` | 32 | channel gains/biases, не decision rules |
| `hidden_affine` | 10 | exact affine coefficients над neural hidden states |
| `acoustic_kernel` | 8 | точные frontend kernels; частично interpretable, но не полный recognizer |
| `recurrent_hidden` | 6 | recurrent nonlinear state; symbolic exact extraction не получается |
| `exact_margin_rule` | 4 | exact pairwise linear inequalities in joiner hidden space |
| `token_prototype` | 1 | embedding vectors/neighbors можно audit'ить |
| `symbolic_token_kernel` | 1 | token-history kernel auditable, но не acoustic frontend |
| `conditioning_vector` | 1 | language conditioning vector |

Concrete examples are in `inventory/weight-rule-examples.json` and `inventory/joiner-margin-feasibility.json`:

- decoder LSTM interpolation gate: `0.15478265285491943` (`decoder.lstm_gate_m.g`);
- encoder final downsample softmax: `[0.009267890351764903, 0.9907321096482351]`;
- duration0-vs-duration1 margin bias `0.41170167922973633`, unit-box bound `[-92.80152130126953, 93.62493133544922]`, top hidden indices `[102,338,436,425,375]`;
- `joiner.output_linear.weight` provenance: int8 tensor, shape `3104x512`, group 512, row scales; exact decoded algebra is documented with raw/scale offsets in the inventory.

### Hypothesis A: exact joiner inequalities

Exact rule form:

```text
A beats B iff dot(W[A]-W[B], tanh(encoder_projection+decoder_projection)) + bias_delta > 0
```

Every hidden component is bounded to `(-1,1)`, so a worst-case interval can be computed exactly from stored weights. Example `▁время` token 1570 vs `▁да` token 1167:

- bias delta `-0.06612038612365723`;
- unit-box interval `[-157.77800393104553, 157.64576315879822]`;
- L1 mass `157.71188354492188`;
- not decisive under the unit box;
- even keeping 384/512 largest coefficients leaves worst-case omitted L1 `6.547965049743652`; only all 512 coefficients are exact without a hidden-state distribution.

Sampled audit over 5,000 Cyrillic-token pairs:

- always-decisive pairs: `0/5000` (`0.0`);
- bias-dominated pairs: `0/5000`;
- mean pairwise L1 `173.0179`, p95 `203.9722`; mean absolute bias delta only `0.0527`.

Negative conclusion: the inequalities are mathematically real and exactly weight-derived, but they are not standalone non-neural speech rules. Their input is still a neural hidden vector. Pruning them without a distribution over hidden activations is not exact; deriving such a distribution empirically becomes a speech/statistical model rather than pure weight extraction. Dense AOT lowering of the network was not used and would not count as rule extraction.

## 2.1 Tokenizer inventory and exact BPE roundtrip evidence

Full machine-readable artifacts:

- `inventory/tokenizer-vocabulary-3104.json`, SHA256 `c3589b2ddf32bd98e956062d758f2c3345b4400de1a708b41779576c19c0a481` (ordered IDs, exact UTF-8 bytes, offsets, class, storage provenance, embedding/joiner statistics);
- `inventory/tokenizer-vocabulary-3104.csv` compact ID/piece table;
- `inventory/tokenizer-roundtrip-validation.json`, SHA256 `0e99ecc885e3f902b946f7abfd90e5bc467c22ea6b270d9584cfb22e106addbd`.

Observed exact format facts:

- 3,104 ordered pieces after the tensor table; pieces region SHA256 `c7b6c3d9d8cac09635d930f7b7ccfbc21aebc23fdd91706de2077b0ef1961daa`; no trailing bytes after the pieces table;
- strings are `u16le byte length + exact UTF-8 bytes`; IDs are storage order;
- `blank=0`, `shared=32`, `lang_size=1024`, `n_langs=3`, `context=2`; blocks: shared 0..31, first/English 32..1055, Russian 1056..2079, Ukrainian 2080..3103;
- upstream Russian emission uses shared+first+Russian blocks and filters Ukrainian-owned `ґҐ` (`vendor/tinyasr/src/model.rs:1712-1733`);
- BPE encoding for context/hotwords is exact dynamic programming: minimum piece count, tie by lowest token-ID sum, each word prefixed with U+2581 (`vendor/tinyasr/src/context.rs:239-329`);
- no training frequency table exists in TZF. Low ID is only the upstream tie-break frequency proxy; do not treat IDs as measured frequency counts;
- concrete anomaly recorded exactly: upstream `text.rs` hard-codes `EOU_TOKEN=12`, but ID 12 in this TZF3 piece table stores the double-quote piece `"`. This is an observed compatibility/semantics collision, not an inferred intent.

Validation against an isolated compile-only copy of upstream `context.rs` (production source unchanged; only visibility/doc-comment mechanical patch in `/tmp`):

- 41/41 deterministic Russian/mixed fixtures encodable;
- 41/41 exact orthographic roundtrips;
- 0 mismatches between independent Python byte-level implementation and upstream Rust encoder;
- MSC command lexicon: 36/36 unique alphanumeric word forms encodable, mean 2.5 pieces, only 6 single-piece words;
- FLEURS Russian validation reference word forms already present in benchmark artifacts: 1813/1813 encodable, mean 3.568 pieces, only 133 single-piece words.

Interpretation boundary: universal encodability is not vocabulary quality or acoustic recognition. Most Russian words are fragmented into multiple BPE pieces; pieces are subword text symbols, not phones, words, or acoustic rules.

## 2.2 Offline instrumented teacher tracing

`research/tinyasr-instrumented` is an isolated copy of the pinned Apache-2.0 TinyASR sources. Production `vendor/tinyasr`, the bridge, model and weights are unchanged. The copy makes `model` visible to a research binary and adds opt-in trace output for:

- every encoder stack output, pre-downsample full hidden matrix, final 25 Hz encoder output and joiner encoder projection as raw little-endian f32 binaries plus shape/statistics;
- initial/emitted decoder output summaries and LSTM norm;
- greedy/beam TDT joiner evaluations: top-8 token ids/pieces/raw logits/logprobs/margins, all five duration logits/logprobs, frame/hypothesis/round;
- beam candidate token-duration transitions and greedy token/blank duration transitions.

Validation of the instrumented copy itself: `cargo test --release` passed 35/35 unit tests plus 2/2 doctests; `trace_teacher` builds. A 1-second MSC file traced in `wall=0.34s, cpu=0.24s, maxrss=54,240KiB` on this VM after the binary was built.

Representative raw sample: `results/teacher-traces-sample/backward-2023-06-23-14-12-48/`, with checksums in `trace-provenance.json`. Input is licensed MSC Russian `backward/2023-06-23-14-12-48.wav` (`назад`). The same encoder binaries are shared by beam1/beam4. Observed token alignment difference:

- beam1: `▁На` frame 8 (0.32s), `за` frame 12 (0.48s), `д` frame 16 (0.64s), `.` frame 20, quote/EOU-id12 frame 21;
- beam4: `▁На` frame 10 (0.40s), `за` frame 14 (0.56s), `д` frame 18 (0.72s), `.` also frame 18, quote/EOU-id12 frame 21;
- beam4 events contain 95 joiner steps and 380 beam candidates for this one-second file, enough for top-k/margin/duration analysis.

Important interpretation boundary: these activations and logits are teacher neural internals. They are offline supervision/provenance for extraction experiments, not a valid runtime mechanism for the Pure Blood recognizer.

## 3. Corpus, split, license, provenance

Corpus: raw Russian subset of Multilingual Speech Commands, rehost `artur-muratov/multilingual-speech-commands-3lang-raw`, revision `0a1e90d8c6783dc5376ecc9089d32dd75f44ed99`, license metadata CC-BY-4.0. Audio is not vendored. `data/msc-ru-manifest.jsonl` contains per-file SHA256, duration, split, Russian canonical text, phoneme-like broad tokens, source/provenance fields.

- rows: 1,625;
- labels/commands: 35;
- all files verified mono PCM16 WAV 16 kHz;
- train/validation/heldout rows: 1,010/359/256;
- recording-session proxies: 21/7/7;
- manifest SHA256 `1c46989de4fe49db9dace0aa855125d72e5bdee482bd264ee03821f63aa0100f`.

Speaker-metadata limitation: the released Russian filenames expose recording timestamps, not verified speaker IDs. The split is contiguous-recording-session-proxy disjoint, not proven speaker-disjoint. This is a real BLOCKED caveat; do not call it exact speaker-disjoint evidence.

The finite lexicon is the 35-command set (`назад`, `вперед`, `направо`, `налево`, `вниз`, `вверх`, `иди`, `стой`, digits, short nouns/commands, etc.). `phonemes` in the manifest are broad orthography-inspired tokens for audit/FSM inspection, not a validated phonetic transcription standard.

## 3.1 Hypothesis comparison at a glance

| hypothesis / variant | standalone Pure Blood possible? | best measured heldout evidence | verdict |
|---|---|---:|---|
| A exact joiner margins/pruned inequalities | no: input remains neural hidden vector | 0/5000 sampled Cyrillic pairs universally decisive; pruning not exact without hidden distribution | mathematically exact but negative as standalone ASR |
| B sparse aggregate decision tree | yes | validation 0.2841, heldout 0.2422 | implemented, negative quality |
| C concatenative orthographic-unit FSM composition | yes in principle | validation 0.47075, heldout 0.42188 | implemented offline, negative versus whole-word templates |
| C whole-word finite-lexicon DBA2 + DTW + reject | yes | validation 0.938719, heldout raw top1 0.90625, accepted coverage 0.78906 | selected limited-domain proof-of-concept |

## 4. Hypotheses B and C implementations

### Hypothesis B: sparse decision trees over aggregate acoustic statistics

Implemented in `scripts/build_rule_artifacts.py` and executable in Blood through `mode:"tree"` in `rules-b-tree.json`.

Explicit aggregate features: length, peak energy, mean/std/min/max of 13 cepstral coefficients (54 features). sklearn is used only offline to induce thresholds; the exported artifact is explicit tree nodes `(feature, threshold, left,right,label)`, and execution is pure Blood.

Result: negative. Best validation depth 8 tree:

- validation accuracy `0.2841`;
- heldout screening accuracy `0.2422`;
- Pure Blood runtime reproduced the same heldout accuracy `0.2421875`, confirming implementation parity; raw output `results/rules-heldout-tree-blood.jsonl`.

Conclusion: sparse global aggregate threshold trees are interpretable but far too weak for this 35-way task. They are retained as a negative result, not as the product runtime.

Activation-prototype extraction was initially bounded by API encapsulation: the public `tinyasr::Models` interface does not expose `encode_audio`; the encoder-output method exists only on the private internal `model::Model` (`vendor/tinyasr/src/model.rs`). That boundary is now handled explicitly in an isolated research-only copy, not in production: see section 2.2. Even with traces, activation-threshold rules cannot be executed at runtime without either the neural encoder or a proven DSP bridge to equivalent discrete states; they are supervision/extraction evidence, not valid hidden neural inference in the final runtime.

### Hypothesis C: finite lexicon + explicit MFCC/delta templates + DTW + reject

Implemented as the main runtime:

1. pre-emphasis `0.97`;
2. 25 ms frames / 10 ms hop;
3. explicit radix-2 FFT length 512;
4. 26 triangular mel filters;
5. 13 cepstral coefficients;
6. utterance mean+variance normalization;
7. first-order delta coefficients appended explicitly (26 dimensions total);
8. deterministic energy trimming and absolute-energy silence gate;
9. finite set of DTW prototypes/templates;
10. label-level nearest distance, margin, max-distance/min-margin reject;
11. online partial/stable/final simulation.

The final CLI reuses already computed UV/delta frontend frames for final recognition (`recognize_samples_prefetched`) instead of running the frontend twice; this is an implementation optimization only and does not change distances/predictions. Streaming partials still intentionally recompute the bounded prefix because incremental frontend caching is future work.

Artifact `rules-c-dtw.json` uses `dba2`: two deterministic DTW-barycenter prototypes per label, 70 templates total. Each template carries source recording IDs+SHA256 provenance in `sources`; centroids are derived offline from licensed train speech. No teacher hidden activations are used in this artifact.

Validation candidate comparison before final heldout evaluation:

| candidate | templates | validation accuracy |
|---|---:|---:|
| all train recordings | 1010 | 0.924791 |
| medoid12 | 420 | 0.824513 |
| medoid16 | 560 | 0.844011 |
| medoid24 | 840 | 0.913649 |
| even12 | 420 | 0.857939 |
| even16 | 560 | 0.863510 |
| even24 | 840 | 0.896936 |
| DBA1 | 35 | 0.924791 |
| DBA2 | 70 | 0.938719 |
| DBA3 | 105 | 0.944290 |
| DBA4 | 140 | 0.938719 |

`dba2` was selected as the smallest candidate within 1 percentage point of the best validation result. Because this research iterated interactively, heldout is not a pristine one-shot statistical confirmatory split; treat it as measured heldout evidence, not proof of future distribution generalization.

#### Concatenative orthographic-unit FSM ablation

A separate offline experiment (`scripts/evaluate_phoneme_fsm.py`, raw summary `results/msc-phoneme-fsm-results.json`) tests the FSM/WFST-like composition part of hypothesis C. It is intentionally explicit and non-neural: broad orthography-inspired units are uniformly segmented inside isolated training words, resampled to 8 frames per unit, averaged into unit prototypes, then concatenated according to a finite-state lexicon. It is **not** a validated phonetic WFST because MSC has no aligned phonetic transcript.

| composition variant | units | covered labels | validation acc | heldout acc |
|---|---:|---:|---:|---:|
| plain units | 24 | 35/35 | 0.33426 | 0.25781 |
| position-conditioned units | 46 | 35/35 | 0.47075 | 0.42188 |

Artifacts: `artifacts/rules-c-phoneme-fsm-plain.json` SHA256 `e67a6dcb09a8f3c9607fd226268f1769f267fed7d401b5e370d97ca69084df7d`, and `artifacts/rules-c-phoneme-fsm-positioned.json` SHA256 `ce82b233e2c93ec7cfce9c238dc2b564edaeda48bc804f3183f822cc4641eb3c`.

Negative conclusion: compositional orthographic-unit templates are much worse than whole-word DBA templates (`25.8–42.2%` vs `90.625%` raw heldout). Uniform segmentation destroys coarticulation and timing. A real phoneme/WFST route needs aligned phonetic transcripts or evidence-backed segmentation; current data do not justify claiming a valid symbolic phoneme model.

## 5. Pure Blood correctness and parity evidence

Blood unit/compile status during final local development:

- `blood check`: pass;
- `blood lint`: zero findings; `blood-lint.json` explicitly allows `unwired_export` because this research package intentionally exposes audited exact-rule helpers that are not part of the selected DTW runtime, plus one positional CLI-argument style advisory;
- `blood test`: 15/15 pass in the current slimmed package (the older infrastructure-only scaffold is preserved uncompiled under `legacy/`);
- native `blood build`: pass.

Frontend parity against the offline Python extraction harness on heldout:

- predictions differing: `0/256`;
- max absolute DTW-distance difference: `5.807095346810343e-07`;
- mean absolute difference: `1.438380492317648e-07`.

This validates that Blood FFT/mel/DCT/UV/delta implementation is numerically equivalent within float approximation error; it is not merely a tone-test infrastructure demo.

## 6. Locked heldout results, clean isolated commands

Raw rows: `results/rules-heldout-blood.jsonl`; summary: `results/rules-runtime-summary.json`; offline induction summary: `results/msc-rule-benchmark-summary.json`.

| metric | Pure Blood rules C |
|---|---:|
| heldout rows | 256 |
| top-1 raw accuracy before reject | **0.90625** |
| accepted coverage | 0.7890625 |
| accepted accuracy | 0.9554455 |
| false accepts | 9/202 accepted |
| false-accept rate among accepted | **0.0445545** |
| overall accepted-correct / all rows | 0.75390625 |
| WER-like error counting reject as error | 0.24609375 |
| CER-like error counting reject as error | 0.24082031 |
| rejected rows | 54 |

Interpretation: the >=85% limited-lexicon ambition is met for raw top-1 accuracy (`90.625%`) and false accept among accepted is `<5%` (`4.455%`), but only barely for false accept. If accuracy is defined as correct accepted over all inputs including rejects, the system is `75.39%`; coverage/reject tradeoff is explicit, not hidden.

## 7. Negative/OOV controls

`results/rules-negative-controls.json`: 100 controls.

| control kind | rows | false accepts |
|---|---:|---:|
| digital silence | 4 | 0 |
| deterministic white noise | 36 | 0 |
| tones (infrastructure controls only, not speech evidence) | 10 | 0 |
| continuous Russian FLEURS validation speech outside the finite lexicon | 50 | 0 |
| total | 100 | **0** |

An accepted in-vocabulary output on any of these inputs would count as false accept. None occurred with the selected reject thresholds and absolute-energy gate.

## 8. Digital robustness stress

`results/rules-robustness.json`, 2,560 rows. These are controlled digital transformations only: quiet is not whisper, tempo is not natural fast speech, noise is synthetic additive white noise.

| variant | top1 raw | coverage | accepted acc | accepted FA rate |
|---|---:|---:|---:|---:|
| clean | 0.90625 | 0.78906 | 0.95545 | 0.04455 |
| quiet gain 0.5 | 0.90625 | 0.78906 | 0.95545 | 0.04455 |
| quiet gain 0.25 | 0.90234 | 0.80078 | 0.95610 | 0.04390 |
| clipped | 0.89844 | 0.75781 | 0.95876 | 0.04124 |
| noise 20 dB | 0.85547 | 0.73828 | 0.90476 | 0.09524 |
| noise 10 dB | 0.77344 | 0.48047 | 0.86992 | 0.13008 |
| noise 0 dB | 0.12500 | 0.0 | n/a no accepts | 0.0 |
| digital slow 0.8x | 0.64062 | 0.41797 | 0.88785 | 0.11215 |
| digital fast 1.2x | 0.71484 | 0.55078 | 0.85106 | 0.14894 |
| digital fast 1.4x | 0.36328 | 0.17969 | 0.58696 | 0.41304 |

Clear boundary: white noise at 10–20 dB degrades precision/coverage; digital tempo changes degrade sharply because templates are duration/shape dependent; 1.4x is not acceptable. UV normalization makes simple digital gain nearly invariant, as expected.

## 9. Streaming latency and CPU/resource evidence

Deterministic injected-WAV simulation, 20 ms chunks, endpoint 100 ms, partial cadence 80 ms. Timestamps are input-timeline positions and exclude wall-clock scheduling jitter; CPU/audio is measured separately. Not microphone capture.

`results/rules-stream-eval.json` / `rules-runtime-summary.json`:

| metric | value |
|---|---:|
| first accepted partial coverage | 0.785156 |
| first correct partial coverage | 0.738281 |
| correct stable coverage | 0.449219 |
| first stable wrong count/rate | 1 / 0.003906 |
| final correct coverage | 0.726562 |
| unknown/reject rate in streaming | 0.253906 |
| mean revision count | 1.8047 |
| mean wrong partial count | 2.3906 |
| word-end→correct stable p50/p95 | **0.045s / 0.138s** |
| word-end→final p50/p95 | 0.195s / 0.375s |
| EOF→final p95 | 0.0s (usually finalized before file EOF) |

Stability rule is validation-calibrated: two equal accepted partials with margin >=1, or one accepted partial with margin >=2. It trades lower coverage for very low false-stable rate. The stable-word p95 target `<=250ms` is met for emitted correct stable events in this limited domain (`138ms`), but correct stable coverage is only `44.9%`; this is not a complete solution for every utterance.

CPU/process measurements on 255.9995 audio seconds:

| mode | CPU sec | CPU/audio second | wall | max RSS observed |
|---|---:|---:|---:|---:|
| batch final-only recognition | 1.361392 | **0.005318** | 1.362077s | 16,384 KiB child max |
| batch streaming simulation incl. partials | 6.798834 | **0.026558** | 6.800148s | 16,384 KiB child max |

Binary startup without rules parse: mean ~0.731ms, p95 ~1.099ms over 20 runs. Process startup+rules JSON parse measured separately around p50 ~6.9ms/p95 ~14.6ms. Rules artifact is 797,205 bytes; binary 391,352 bytes.

## 10. Controlled teacher comparison on identical heldout files

Teacher: pinned Telegram TinyASR through existing Rust bridge, beam4, file mode. This is an open-vocabulary neural ASR system, not a finite-command classifier; comparison is therefore deliberately unfair in both directions and is only a controlled boundary/benchmark. Raw teacher output is in `results/teacher-msc-heldout/`.

| metric | TinyASR teacher file mode | Pure Blood rules |
|---|---:|---:|
| rows | 256 | 256 |
| exact normalized single-command match | 0.58203125 | raw top1 0.90625; accepted-correct/all 0.75390625 |
| empty hypotheses | 100 | 0 final recognitions, 54 rejects |
| WER reported by existing harness | 0.416015625 | 0.24609375 counting reject as error |
| elapsed mean per file | 0.04222s wall/file | batch process CPU/audio 0.005318; streaming simulation CPU/audio 0.026558 |
| CPU user+sys for full 256-file run | 27.47 CPU-s | 1.361392 CPU-s final-only; 6.798834 CPU-s streaming simulation |
| CPU/audio second | ~0.1073 | **0.005318 final-only / 0.026558 streaming** |

Rules runtime therefore shows approximately **4.04x lower CPU than teacher** in streaming simulation and ~20.2x lower in final-only batch on this narrow corpus. This does **not** imply general ASR superiority: teacher open-vocabulary accuracy/domain and endpoint behavior on 1-second isolated commands are a difficult mismatch; rules runtime knows a closed 35-word lexicon and rejects everything else.

A permissive teacher VAD variant (`teacher-msc-heldout-vad001`) was worse on these clips: exact `0.4258`, empty 144, mean elapsed `0.0953s`; retained as negative/control evidence.

### Paired realtime-injected same-recording comparison, n=100

`results/rules-vs-teacher-live-paired100.json` compares identical MSC recording IDs. Teacher numbers are wall-clock injected realtime values including process scheduling; rule numbers are deterministic input-timeline event positions excluding scheduling jitter. This comparison is therefore useful but not a strict wall-clock equivalence proof.

| metric | teacher adaptive beam3 | Pure Blood rules C |
|---|---:|---:|
| row-wise WER / error counting reject | 0.43 | 0.24 |
| empty/no output rate | 0.27 | implicit in error/reject; accepted coverage 0.80 |
| first partial/correct-partial coverage | 74/100 any partial | 73/100 correct accepted partial |
| first partial/correct partial after onset p50/p95 | 0.401s / 0.650s | 0.350s / 0.530s |
| stable-word/correct-stable coverage | 65/100 stable-to-final first word | 40/100 correct stable |
| stable after onset p50/p95 | 0.454s / 0.674s | 0.455s / 0.594s |
| correct stable after word end p50/p95 | not measured in teacher harness | 0.045s / 0.145s |
| final after input EOF p50/p95 | 0.076s / 0.113s | rule endpoint usually finalizes before file EOF; not directly comparable |
| overflow rows | 0 | 0 in deterministic simulation |

Do not interpret this as overall ASR superiority. Teacher remains open-vocabulary; rules runtime is closed-vocabulary and gains accuracy/latency partly by rejecting/outscoping everything outside 35 isolated commands.

## 11. 30-minute injected soak

The soak script performs an accelerated deterministic injected-file streaming simulation over repeated heldout clips. It is not realtime microphone capture and does not prove hardware drop behavior. Measured summary in `results/rules-soak-30min-summary.json`; raw events in `results/rules-soak-30min-events.jsonl`:

- rows repeated: 1,801;
- simulated input audio: 1,800.9965 seconds;
- wall time: 56.4816 seconds, CPU time: 56.4741 seconds;
- CPU/audio second: 0.03136;
- completed row IDs: 1,801/1,801, missing rows 0;
- child max RSS: 17,024 KiB;
- events: 12,167 total, 1,209 stable, 1,373 final, 463 unknown;
- return code 0 and empty stderr.

This proves no row loss in the accelerated offline streaming harness; it is explicitly not realtime microphone capture.

## 12. Exact reproduction commands

From repository root, with Blood v0.0.26 and `BLOOD_CC=/usr/bin/clang-19`:

```sh
# corpus manifest/provenance; expects raw MSC cache at /tmp/msc-raw/ru
python3 research/rules-blood/scripts/build_msc_corpus.py

# tensor/operator map and concrete joiner examples
python3 research/rules-blood/scripts/build_weight_rule_map.py
python3 research/rules-blood/scripts/analyze_joiner_rules.py

# offline induction and machine-readable artifacts
python3 research/rules-blood/scripts/build_rule_artifacts.py

# hypothesis-C concatenative orthographic-unit FSM ablation/negative evidence
python3 research/rules-blood/scripts/evaluate_phoneme_fsm.py

# pure Blood build/test
cd research/rules-blood
blood check .
blood lint .
blood test .
blood build . -o /tmp/tiny-rules
cd ../..

# final heldout/runtime evidence
python3 research/rules-blood/scripts/run_rule_evaluation.py --binary /tmp/tiny-rules
python3 research/rules-blood/scripts/run_negative_controls.py --binary /tmp/tiny-rules
python3 research/rules-blood/scripts/run_rules_robustness.py --binary /tmp/tiny-rules
python3 research/rules-blood/scripts/run_rules_soak.py --binary /tmp/tiny-rules
python3 research/rules-blood/scripts/compare_rules_teacher_live.py

# teacher comparison inputs: semantically identical committed manifest
# data/msc-heldout-teacher-manifest.jsonl, 256 rows,
# SHA256 7da4308345de9854a8c6d4b870289e915e2371416e0c9ec3d891d090694017c7
python3 research/rules-blood/scripts/build_teacher_manifest.py
python3 scripts/benchmark_file.py research/rules-blood/data/msc-heldout-teacher-manifest.jsonl --split all --out /tmp/teacher-msc-heldout
python3 scripts/benchmark_file.py research/rules-blood/data/msc-heldout-teacher-manifest.jsonl --split all --vad-on 0.01 --out /tmp/teacher-msc-heldout-vad001
python3 scripts/benchmark_live_injected.py research/rules-blood/data/msc-heldout-teacher-manifest.jsonl \
  --split all --per-lang 100 --out /tmp/teacher-live-msc-heldout --realtime --low-cpu \
  --redecode-onset-ms 80 --redecode-refresh-ms 80 --redecode-warmup-ms 800 \
  --redecode-backoff-ms 640 --final-beam 3 --stable-partials

# single-file usage
/tmp/tiny-rules deps
/tmp/tiny-rules recognize research/rules-blood/artifacts/rules-c-dtw.json input.wav
/tmp/tiny-rules stream research/rules-blood/artifacts/rules-c-dtw.json input.wav 20 100
```

## 13. Honest BLOCKED/boundaries

- Not open-vocabulary parity. Finite 35-command isolated lexicon only.
- Not exact speaker-disjoint proof: raw MSC redistribution lacks speaker IDs; split is recording-session-proxy disjoint.
- Not real microphone evidence: all measurements are injected files/offline simulation.
- Human whisper, accented Russian, natural exceptionally-fast human speech: BLOCKED/no licensed labelled corpus in this environment; digital quiet/tempo stress is not a substitute.
- Natural continuous free speech: FLEURS continuous speech is used only as OOV negative evidence; segmenting/transcribing it with this finite recognizer is out of scope.
- Exact global weight-to-rules equivalence: impossible/not achieved; hypothesis A is negative for standalone use.
- Decision trees: implemented but negative (~24–28% accuracy).
- DTW template system is sensitive to digital tempo/noise; noise 0dB is mostly rejected, tempo1.4 false accepts are unacceptable.
- Stable correct coverage is 44.9%, so low stable latency is conditional on emitted stable events.
- Raw speech-derived rules are licensed data-derived prototypes, not rules extracted solely from TinyASR weights. Weight-derived joiner inequalities are documented separately and do not drive runtime.

## 14. Prioritized roadmap

1. Obtain/licence isolated Russian speech with exact speaker IDs and more speakers; rerun a truly speaker-disjoint split.
2. Expand lexicon gradually 35→50→100 only if heldout and false-accept gates remain green; do not jump to free speech.
3. Learn/derive explicit duration-invariant alignment or adaptive endpointing; digital tempo stress shows the current largest robustness boundary.
4. Improve rejection calibration with speaker-independent validation and per-class thresholds plus shrinkage, while tracking coverage.
5. Implement incremental frontend/template caching in Blood for lower streaming CPU; current CPU already passes the narrow 2x target but recomputes prefixes.
6. Investigate phoneme/subword templates only after validating phonetic transcripts; current phoneme-like tokens are orthographic proxies, not a true WFST phoneme model.
7. Use teacher TinyASR offline for error analysis/curriculum comparison only; never as hidden runtime fallback.

## 15. Continuous teacher-guided extraction milestone (2026-12-30, supersedes earlier speech-only-only boundary)

This section reports the newer teacher-first extraction round. Earlier sections remain important negative/baseline evidence, but statements that the runtime is only speech-derived are superseded by the teacher-guided phone-composite artifacts below.

### Instrumented offline teacher and exact forced TDT alignment

Production `vendor/tinyasr`, model weights and the verified neural bridge were not changed. A separate research-only copy `research/tinyasr-instrumented` exposes encoder/token traces and implements exact constrained forced TDT dynamic programming over `(encoder frame, target token position)`. Because the stateless decoder prefix is fixed, decoder outputs for every target prefix are precomputed; transitions use exact token/blank log-softmax values and TDT durations 0–4. The trace contains tensor/model provenance, token IDs/pieces, forced score, events, and flattened per-frame token/blank/duration log-probability curves (`forced_curve_states` explicitly records the `n+1` state width).

Corpus: 1,008 licensed MSC Russian train traces, up to 32 usable rows per command. Example forced alignment for `backward/2023-08-14-09-36-45` (`назад`): `▁На` emitted at output frame 8/duration 4, `за` at 16/4, `д` at 20/2. Output frames are 25 Hz. Token activation curves are plateaus rather than acoustic durations; TDT duration values are transition skips, not phone durations. Empirical activation-center spacing over 560 traces had mean 3.28 output frames (≈131 ms/subword unit). This is evidence for segmentation supervision, not a claim that teacher logits are directly executable rules.

### Teacher-guided acoustic bridge actually used

The working bridge is:

1. forced target token sequence from the instrumented teacher;
2. activation-center segmentation of forced token log-probability plateaus;
3. fixed feature offset `-14` 10-ms frontend frames, selected on validation in earlier sweeps;
4. explicit non-neural MFCC-like frontend (25 ms/10 ms, 512 FFT, 26 mel bands, 13 cepstra, UV normalization);
5. Moscow/MFA Russian pronunciation dictionary entries mapped onto tokenizer-piece intervals by explicit orthographic non-soft-letter counts;
6. context-dependent phone-group units (`left|unit|right`, word-boundary markers);
7. DTW/DBA clustering (3 variants/unit), compile-time composition into whole-command templates, induction selection of 8 variants/label;
8. static lifter: cepstra 0–4 weight 1.0, cepstra 5–12 weight 0.55; Sakoe-Chiba-style integer-proportional DTW band 8 frames.

The final Blood runtime contains only explicit templates, finite lexicon labels, reject thresholds and DSP/DTW code. It does not contain teacher weights, neural activations, ONNX, Python/Rust ASR, hidden dense layers, network access or a teacher fallback. `deps` output remains all false for ML/LLM/ONNX/network/teacher/model-file requirements.

### Licensed phonetic lexicon and corpus corrections

`data/ru-mfa-pronunciation-35.json` is a compact extracted artifact from Montreal Forced Aligner `russian_mfa` v2.0.0a. Upstream release metadata states CC-BY-4.0; source dictionary SHA256 `9d5a2ee5f137265891e349ea7131d80ef02bb505fc0f15681fe121f28bd956b2`, 27,862,291 bytes. It covers all 35 target texts, including splitting the multiword `ух ты`; target phone inventory size 43. Attribution is embedded in the artifact.

`data/fleurs-ru-exact-speaker-manifest.jsonl` now provides exact speaker IDs for 356 FLEURS Russian validation rows/150 speakers with locked speaker-disjoint train/validation/heldout partitions (199/88/69 rows; 83/37/30 speakers). Older Tiny text that said FLEURS was CC-BY-SA-4.0 was wrong; upstream HF card/API metadata observed on 2026-12-30 says CC-BY-4.0, and the files have been corrected.

MSC remains the source of the 35-command isolated-word benchmark. Its filenames do not expose verified speaker IDs, so speaker-disjointness is not proven; timestamp/session proxies are not exact speakers. Also, earlier exploratory sweeps inspected MSC heldout repeatedly, so that heldout is methodologically contaminated for model selection. Current validation-first selection is reported, but the clean final-test requirement is not fully satisfied by MSC. FLEURS exact-speaker data is continuous speech and is not a drop-in isolated-command replacement.

### Paired comparison on identical MSC validation/heldout rows

Raw top1, no reject, same 35-command rows, same explicit frontend/lifter and band-8 runtime unless noted:

| system/rule source | validation raw | heldout raw | interpretation |
|---|---:|---:|---|
| speech-only whole-word DTW baseline | 337/359 = 93.87% | 231/256 = 90.23% | strong closed-domain baseline, not teacher-derived |
| teacher-guided orthographic pieces, no phone context | 316/359 = 88.02% | 217/256 = 84.77% | teacher transfer but weaker |
| explicit phone groups without context | 309/359 = 86.07% | 217/256 = 84.77% | too coarse/confusable |
| teacher-guided context-dependent phone groups | 320/359 = 89.14% | 230/256 = 89.84% | best teacher-derived standalone; near speech baseline |
| union speech baseline + teacher phone-composites | 341/359 = 94.99% | 240/256 = 93.75% | best validated runtime; teacher adds +3.52 pp heldout over speech-only |

The teacher-guided context system closes most of the gap to the closed-domain whole-word baseline, but does not beat it standalone. The union benefit is the clearest measured teacher benefit: 90.23% → 93.75% heldout raw. This is still narrow-domain evidence, not open-vocabulary parity.

Negative/ablation results in this round:

- forcing only rows where teacher text agrees with reference reduced usable rows to 770/1008 but did not improve quality in the first experiment; hard/variable rows carry important acoustic coverage. Weighting agreement rows by duplication was also not beneficial. These filtering experiments initially suffered a harness argument regression, so they are not treated as final proof; the default all-row extraction remains validated.
- curve-DP token/blank segmentation was poor because token curves represent conditional emission confidence, not acoustic occupancy; activation centers are a hack that works better empirically.
- final-token curves can be active at the beginning because forced curves are offline counterfactual decoder-state queries, not causal streaming states. They are valid offline supervision only and must not be represented as causal teacher states.
- triphone/context units reduce sharing/generalization; they help this closed lexicon by capturing coarticulation but are not yet evidence of compositional open-vocabulary generalization.

### Validated union artifact and accuracy/reject gates

Machine-readable artifacts:

- teacher extraction artifact: `artifacts/rules-teacher-phone-tri-dtw.json`, SHA256 `7bacc074d84f065cf7f2c4ef5dcaec5501ce6f346548e13db57b837525c0d3ea`;
- final runtime artifact: `artifacts/rules-union-validated.json`, SHA256 `a8169e6f81b13c95717999c516741d936a2b4759464541afb809665fc8aff49a`, 2,679,740 bytes, 35 labels/340 explicit templates;
- current locally built Pure Blood binary SHA256 `ba8326277da87ab96db6602fcda900e0ccaced5f72cc002158ed6b84452dba7f`, 399,224 bytes (CI/reproduction should rebuild rather than trust this binary).

Validation-selected reject configuration: `max_distance=3.176740371442161`, `min_margin=0.04747091636707346`, chosen on validation by highest accepted-correct/all subject to coverage ≥85% and false accept <5%. Results:

| metric | validation | heldout |
|---|---:|---:|
| raw top1 | 94.99% | 93.75% |
| accepted coverage | 98.61% | 95.70% |
| accepted-correct/all | 94.15% | **91.80%** |
| accepted accuracy | 95.48% | 95.92% |
| false accept among accepted | 4.52% | **4.08%** |

Thus the first closed-domain gate is met on this contaminated/session-proxy MSC heldout: accepted-correct/all ≥85%, false accept <5%, coverage ≥85%. It is not yet a clean exact-speaker heldout proof.

Negative controls with the final union artifact: 100/100 controls produced no accepted false insertions — 4 silence durations, 36 deterministic white-noise rows, 10 non-speech tones, and 50 FLEURS continuous Russian OOV rows. Tones are controls only and are not counted as speech recognition.

### Digital robustness of final union artifact

`results/rules-robustness.json` is controlled digital transformation evidence only:

| variant | raw top1 | coverage | accepted accuracy | FA among accepted | accepted-correct/all |
|---|---:|---:|---:|---:|---:|
| clean | 93.75% | 95.70% | 95.92% | 4.08% | 91.80% |
| quiet 0.5/0.25 | 93.75% | 96.09% | 95.93% | 4.07% | 92.19% |
| clipped | 92.97% | 94.53% | 95.87% | 4.13% | 90.62% |
| noise 20dB | 86.33% | 92.19% | 89.83% | 10.17% | 82.81% |
| noise 10dB | 73.05% | 78.52% | 81.09% | 18.91% | 63.67% |
| noise 0dB | 10.94% | 1.56% | 75.00% | 25.00% | 1.17% |
| digital slow 0.8x | 78.12% | 79.69% | 82.84% | 17.16% | 66.02% |
| digital fast 1.2x | **80.47%** | 91.41% | 82.91% | 17.09% | 75.78% |
| digital fast 1.4x | **52.34%** | 75.78% | 59.79% | 40.21% | 45.31% |

Fast digital speech improved from the earlier speech-only raw 71.5%/36.3% at 1.2x/1.4x to 80.5%/52.3%, but 1.4x remains unacceptable and false accepts are high. These are digitally resampled fixtures, not natural fast human speech.

### Incremental streaming frontend and genuine stdin PCM runtime

The streaming implementation now has an incremental frontend state: it appends 10/20/40 ms PCM chunks, computes only newly complete overlapping 25 ms frames, keeps exact batch framing/pre-emphasis, and reuses those frames for partial recognition. A Blood test proves incremental output exactly equal to batch `frontend_sequence_uv` on a deterministic fixture. In exact event-output comparison on 256 heldout rows using the original speech-only artifact, incremental streaming produced byte-identical event tuples while wall/CPU time improved from 6.98/6.96 s to 6.17/6.15 s (about 11.6% less CPU). The remaining cost is dominated by DTW, so this is not yet a large end-to-end speedup.

The recognizer also has a genuine `stream-stdin` CLI mode accepting raw mono PCM16 16 kHz chunks as they arrive. On the reference `backward` clip, `stream` file mode and `stream-stdin` produced byte-identical event sequences. A short paced smoke injected 6 wall-clock seconds/5 rows with 0 missing final rows, CPU/audio 0.03 and peak RSS about 10 MiB. The full 30-minute paced soak is reported separately only after completion; no accelerated result is substituted for it.

DTW now uses an integer-proportional band of 8 frontend frames. Validation tied band 3/8 at 318/359 correct for the selected teacher artifact; band 8 was retained as the less restrictive choice, not because of heldout tuning. For the final union, 256 heldout final-only batch recognition took about 1.63 s CPU in the local build, and 20-ms streaming batch simulation about 5.11 s CPU. Against the earlier teacher file-mode comparison (~0.1073 CPU/audio second), streaming is roughly 3.6–5x lower CPU depending on harness; this remains a narrow closed-domain comparison.

## 16. Tempo-cascade and stable-emission iteration (continuous round 2)

### Digital-tempo cascade: validated improvement, not speech augmentation

Offline analysis showed that ordinary DTW already normalizes duration, so digitally fast audio still failed mostly because fixed 25 ms analysis windows smear the spectrum. Oracle inverse resampling recovered most errors: on 64-row screening subsets, exact inverse stretch scored 63/64 at 1.2x and 62/64 at 1.4x. A validation-selected cascade was implemented in Pure Blood: score normal audio first; only when best normalized DTW distance exceeds `tempo_cascade_threshold=2.0`, deterministically stretch samples by 6/5 and 7/5 with exact integer-position linear interpolation and choose the lower-distance hypothesis. No neural inference, teacher, extra model data or random augmentation is involved. Partial recognition does not pay this cost; full utterance recognition triggers it adaptively only for poor normal-speed matches.

Measured final-utterance robustness with the cascade (`results/rules-robustness.json`):

| variant | raw top1 before → after | accepted-correct/all before → after | FA among accepted before → after |
|---|---:|---:|---:|
| clean | 93.75% → 93.75% | 91.80% → **92.19%** | 4.08% → **4.84%** |
| quiet | 93.75% → 94.14%/93.75% | 92.19% → 92.97%/92.58% | 4.07% → 4.42%/4.82% |
| clipped | 92.97% → 92.97% | 90.62% → 91.02% | 4.13% → 4.90% |
| digital fast 1.2x | 80.47% → **90.62%** | 75.78% → **90.23%** | 17.09% → **8.70%** |
| digital fast 1.4x | 52.34% → **88.67%** | 45.31% → **87.89%** | 40.21% → **8.91%** |
| digital slow 0.8x | 78.12% → 76.95% | 66.02% → 65.62% | 17.16% → 18.05% |
| noise 20/10/0 dB | 86.33/73.05/10.94% → 87.11/72.66/13.67% | 82.81/63.67/1.17% → 84.38/64.84/1.95% | severe noise remains unreliable |

The fast-digital target improved dramatically, but these are digitally resampled versions of the same isolated recordings, not natural fast human speech. Noise remains a boundary: at 0 dB SNR, coverage is 6.64% and accepted outputs are mostly wrong (70.59% FA among the few accepted). Negative controls after enabling the cascade still give 100/100 zero accepted insertions in batch mode for silence, white noise, tones and continuous Russian OOV files treated as whole inputs.

### Stable-emission validation sweep

Artifact-controlled stable parameters were added: `stable_repeat_margin`, `stable_single_margin`, and `stable_min_completion` (ratio of incremental input frames to matched template frames). Validation-only first-stable sweep:

| repeat/single/completion | first-stable coverage | first-stable accuracy | correct/all | first-stable at p50/p95 |
|---|---:|---:|---:|---:|
| 0.30/1.00/0.70 | 78.55% | 93.26% | 73.26% | 0.68/0.82s |
| 0.40/1.00/0.70 | 75.21% | 94.81% | 71.31% | 0.70/0.82s |
| 0.50/1.50/0.70 | 69.92% | 96.81% | 67.69% | 0.70/0.82s |
| 0.30/1.00/0.50 | 80.22% | 89.24% | 71.59% | 0.68/0.82s |
| 0.25/0.80/0.60 | 82.45% | 89.19% | 73.54% | 0.66/0.80s |

The committed artifact uses the balanced validation configuration `0.30/1.00/0.70`, not the marginal ≥80% configuration, because lower-margin stable emissions lose about 4–8 points of first-stable accuracy. The owner's joint target of stable coverage ≥80% plus reliable stable output is therefore **not yet met**. Absolute times include leading stream position and are not yet exact word-end p95 measurements; they should not be compared directly to the ≤250 ms target without onset/end alignment.

### Critical streaming OOV negative result

Batch whole-file negative controls are not sufficient evidence for streaming OOV rejection. In streaming mode, FLEURS continuous Russian is segmented by energy valleys into short fragments; some fragments genuinely resemble isolated commands. With the balanced stable artifact, a streaming negative-control run produced many accepted partial/stable/final events on continuous Russian: 103 accepted final fragment events across 50 continuous inputs, although silence/noise/tone final false accepts remained zero. Distance/margin/completion threshold sweeps did not find a configuration preserving ≥80–85% command coverage while reducing continuous-OOV row false accepts below 5–10%. This is a real mathematical/domain boundary of a closed isolated-word DTW lexicon, not a small calibration bug: fragments of continuous speech can be acoustically close to valid isolated words. Do not claim streaming OOV rejection. Continuous speech requires word-context/language-model-like explicit constraints or a different segmentation/recognition objective.

### Exact-speaker FLEURS compositional-phone experiment

A separate offline experiment traced 33 shortest licensed FLEURS exact-speaker train rows (max 8 s) through the instrumented teacher, normalized punctuation away, mapped tokenizer pieces to MFA phone groups word-by-word, extracted 396 word-aware context-dependent units plus 256 context-independent backoff units, and composed target command templates entirely from cross-corpus continuous-speech units. Artifact: `artifacts/fleurs-phone-prototypes.json`, SHA256 `dcabee5f942cab0b3f7eb172ee6b5539a79da98ae01957ddb97ba3b940532c64`, 4,143,583 bytes.

Result is strongly negative: only 15/35 target commands could even be composed because many command-specific phone-group contexts are absent in 33 sentences; on rows whose labels were covered, validation accuracy was 12/153 = 7.84% and heldout 9/108 = 8.33%. Likely causes are sparse context coverage, continuous-vs-isolated coarticulation, cross-corpus channel mismatch, heuristic token→phone allocation, and imperfect activation segmentation over long sentences. This does not refute the validated MSC teacher-guided extraction; it bounds compositional/cross-corpus generalization and shows why the current proof remains closed-domain.

## 17. Updated honest boundaries

- The first closed-domain batch gates are met on the contaminated/session-proxy MSC heldout: raw 93.75%, coverage 96.88%, accepted-correct/all 92.19%, FA 4.84% with cascade enabled. Clean exact-speaker heldout remains unavailable for isolated commands.
- Digital fast speech is much improved, but natural fast human speech is still untested.
- Streaming continuous-Russian OOV rejection fails badly; batch whole-file negative controls must not be cited as streaming OOV evidence.
- Stable coverage/reliability tradeoff remains unresolved.
- Incremental frontend is exact, but DTW still recomputes template matching over cached prefixes; no large streaming CPU reduction is claimed beyond the measured 11.6% earlier comparison.
- The final 30-minute wall-clock-paced stdin soak is only evidence after `results/rules-paced-stdin-soak.json` is regenerated/analyzed for the exact current artifact and binary. The soak started before the stable-endpoint/runtime changes and is therefore infrastructure evidence, not final validation of this revision.


## 18. Continuous round 3: stable endpoint, non-speech guard, streaming costs, and scaling boundary

### Provisional endpoint stability is the first stable-coverage improvement without a final-accuracy regression

The streaming runtime now forms a provisional full-utterance hypothesis after three consecutive 20 ms silence chunks (about 60 ms). If that hypothesis is accepted, it is emitted once as `stable`; later duplicate partial recognition is skipped, while finalization still verifies the exact endpoint. The stable gate uses artifact fields `stable_repeat_margin=0.3`, `stable_single_margin=1.0`, `stable_min_completion=0.6`, and `stable_max_distance=2.8`. An endpoint hypothesis cache is invalidated only when the speech endpoint changes; event bytes were identical in a direct before/after comparison before the one-stable behavior was enabled.

Measured with exact binary `/tmp/tiny-rules-final` SHA256 `8887ffab3b8e5bda4c3ddecf60a4f4382369bc16752f9035c7c00861ee2635f7` and artifact SHA256 `a8169e6f81b13c95717999c516741d936a2b4759464541afb809665fc8aff49a`:

| split/mode | raw or final correct coverage | first-stable correct coverage | first-stable accuracy | word-end→stable p50/p95 |
|---|---:|---:|---:|---:|
| validation batch | 95.54% raw | — | — | — |
| validation streaming | 92.20% final | 87.74% | 89.74% | 0.005/0.165s |
| heldout batch | 93.75% raw | — | — | — |
| heldout streaming | 91.80% final | **89.06%** | **92.68%** | **0.045/0.245s** |

Thus the closed-domain stable-coverage ≥80% and word-end stable p95 ≤250 ms targets are now met on the contaminated/session-proxy MSC heldout. This is still not exact-speaker-heldout evidence. First-stable wrong commits remain: 36/351 validation stable commits and 18/246 heldout stable commits. Streaming final accuracy remains lower than batch raw accuracy because VAD segmentation/endpoints are harder than whole-file oracle-ish input.

### Exact non-speech streaming controls improved; continuous Russian OOV still fails

A zero-crossing-rate spread guard was added to the earlier mean cepstral-jump constant-spectrum guard. It is explicit DSP only: reject matches whose cepstra are nearly frame-invariant or whose zero-crossing rate is almost constant. After rebuilding, streaming negative controls (`results/rules-negative-controls-streaming.json`) produced zero accepted final, stable, or partial events for all 4 silence rows, all 36 deterministic white-noise rows, and all 10 pure-tone rows. This removes the previous three tone partial false accepts. It does not solve speech-like input: 47/50 continuous Russian OOV rows still had at least one accepted in-vocabulary event (103 accepted final fragment events, 158 stable events, 407 partial events). Continuous OOV rejection remains a documented failure.

### Streaming CPU and exact static-cepstrum optimization

The union artifact already stores pre-liftered static cepstra. Runtime frontend now has an exact `frontend_sequence_uv_base` path for that artifact instead of computing base cepstra, deltas, and then discarding the delta half. A targeted Blood test proves exact equality of the static-cepstrum prefix, and output-event bytes matched before/after in direct comparison. Current local `/usr/bin/time` measurements for 256 heldout rows are:

- batch final-only: 5.96 s CPU, peak RSS 9,856 KiB;
- 20 ms batch-stream simulation: 7.88 s CPU, peak RSS 9,856 KiB;
- validation batch/stream respectively 6.01/10.61 CPU seconds for 359 rows.

These are noisy single-run VM measurements, not a claims-grade CPU gain. The endpoint cache avoids duplicate full final recognition in some cases, but DTW over all templates remains the dominant cost. Memory is small in this benchmark because each process handles rows sequentially; per-segment stream buffering remains capped at 80,000 samples (5 s).

### Teacher latent-state bridge: correlation exists, explicit DSP prediction is weak

`scripts/analyze_teacher_latent_bridge.py` quantized teacher encoder-output latent means and tested whether explicit MFCC summary statistics can predict them with shallow decision trees. Result artifact `results/teacher-latent-bridge.json` SHA256 `23a335e663956372957b45e0ef0bae56ca03841e670dbb51262c929449e47aa7`: teacher latent states have high mutual information with tokenizer/context keys, but explicit-feature tree prediction is weak. This is evidence that the encoder latent space is behaviorally meaningful but not yet a usable waveform/DSP→symbolic-state bridge. It does not justify putting hidden neural state formulas into the Blood runtime.

### 80-row FLEURS compositional extraction remains strongly negative

The FLEURS exact-speaker trace set was expanded to 80 rows and the compositional artifact regenerated: `artifacts/fleurs-phone-prototypes.json` SHA256 `6c73d9bc93ecec99a83b764b74bee7f73afb9974594692da20df56143067b109`, 10,845,687 bytes. Reproducible evaluator `scripts/evaluate_fleurs_compositional.py` writes `results/fleurs-compositional-eval.json` SHA256 `a8fb46dbc88ffef70c8304827e59cc889e8523c0bda0aea16e9ac21540737a31`. Only 23/35 command phrases could be composed. Accuracy was 3/359 validation (0.84%) and 3/256 heldout (1.17%); even on rows covered by composed labels only 3/236 validation and 3/170 heldout were correct. Scaling sparse continuous-speech traces did not fix cross-corpus/context/channel/coarticulation mismatch. This is a negative result and must not be represented as progress toward open-vocabulary compositional recognition.

### Incremental normalization boundary

Offline causal-normalization experiments are being reran reproducibly after the interim terminal output was lost. The already established boundary remains: current DTW prototypes depend on full-utterance unit-variance normalization. Any genuinely causal mean/variance estimate changes early frames and can invalidate exact prefix caching. A rolling cache that pretends full-utterance UV statistics are known before the end would be mathematically false; therefore no such cache is claimed. Exact/stale normalization, freeze-after-N-frame normalization, and fixed train statistics are explicit candidates, but they are adopted only if validation/heldout quality is preserved.

### Next scaling dataset identified: MLCommons Multilingual Spoken Words Russian

A suitable open scaling corpus has been identified: MLCommons Multilingual Spoken Words, Russian config, CC-BY-4.0, derived from Common Voice, 1-second isolated word clips with exact hashed `speaker_id`, gender, valid flag, keyword, and train/dev/test CSV metadata. Russian is listed as about 137 hours. Local CSV analysis found 484,363 valid rows, 15,864 distinct words, 879 exact speaker IDs. The predefined train/dev/test splits reuse speakers, so they are **not** speaker-disjoint. A deterministic custom hash split is required. At least 105 words satisfy the initial screen of ≥200 train rows, ≥40 validation rows, and ≥20 heldout rows under a 70/20/10 speaker-bucket split. Downloaded local WAV research archives total about 6.3 GiB and are not vendored or redistributed. This is the most credible path from 35 commands to a real speaker-disjoint 100-word evaluation.

## 19. Exact-speaker 50-word scaling and teacher-guided hybrid milestone

### Locked MSW exact-speaker corpus and data scaling result

MLCommons Multilingual Spoken Words Russian is now the controlled isolated-word corpus. It is CC-BY-4.0/Common-Voice-derived and contains exact hashed speaker IDs; local archives remain outside git and are not redistributed. The predefined train/dev/test split reuses speakers, so all experiments below use a deterministic custom hash-bucket speaker split with zero speaker overlap.

Manifest `data/msw-ru-distinct50-d3-train80-manifest.jsonl` SHA256 `f09836e44a06107b8eaa892491c012d22d069d93262204b581398412ee9b5dc6` records per-clip audio SHA256 hashes and selects 50 acoustically distinct words with strong consonant/nucleus difference, 80 different speakers per word in train where available, and exactly 8 validation + 8 heldout rows per word: 4,000 train rows plus 400 validation and 400 heldout rows. Validation and heldout row IDs are unchanged across train-scaling manifests, so scaling comparisons are controlled.

Speech-only validation frontend selection (validation-only) chose edge-preserve trimming `rel=0.005`, `pad=6`, 2-frame averaging, delta cepstra. Pure Blood speech-only single-prototype DBA/DTW results:

| system | validation raw | heldout raw |
|---|---:|---:|
| train24 baseline | 83.75% | 82.5% |
| train80 single prototype | **91.0%** | **89.5%** |
| trainall2 9,683 rows | 89.0–89.5% | not adopted |

Data scaling helps up to about 80 speaker-prototype rows/word, then saturates. A first-100 diagnostic showed nearest-neighbor raw clips at 83% versus about 91% for DBA centroids: speaker averaging/prototypes are important; simply enlarging the audio-template dictionary is not the answer.

### Full exact FLEURS teacher alignment and token duration boundary

The instrumented offline teacher produced forced TDT alignments for all 199 exact-speaker FLEURS train rows. `results/fleurs-teacher-alignment-analysis.json` SHA256 `f146ad7303a055bdf5b2059dbff7b80fbfc1f7977398ab272ffdffb138270caa` records 2,284.38 seconds, 745 forced token uses and 1,095 unique words. Median nonblank emission gap is 0.16 s while TDT token/blank duration p50 is the maximum value 4, confirming again that TDT duration is a transition skip count, not acoustic duration. Activation-center lag median is about -0.04 s but p95 is 2.4 s, so activation plateaus are useful only with robust segmentation and must not be interpreted as exact acoustic boundaries.

The full 199-row compositional artifact now exists (`artifacts/fleurs-phone-prototypes.json`, SHA256 `f3551487e6a8a4b126cf2c1d2172ed492b61f8369a5117898b485ec5e3360462`, 28,440,385 bytes), but prior 80-row compositional recognition was strongly negative and no positive open-vocabulary compositional claim is made. This artifact is research input for token→phone/context statistics, not validated runtime evidence.

### Teacher-guided MSW extraction: segmentation matters more than more independent clips

A complete instrumented TinyASR forced-alignment trace set was generated offline for 4,000/4,000 MSW train rows, beam 1, zero errors, wall 327.153 s (`results/msw-teacher-trace80-summary.json`). Forced scoring is exact constrained TDT dynamic programming, but those token curves are offline counterfactual decoder-state curves, not causal streaming probabilities.

Validation-only comparison of explicit extraction variants:

| extraction/segmentation | validation raw |
|---|---:|
| speech-only train80 baseline | 91.0% |
| forced token-boundary proportional allocation | 42.25% |
| forced duration-weighted proportional allocation | 31.0% |
| activation-center segmentation | 75.75% |
| activation-center + spectral-flux refinement, offset -22 frames | **89.5%** |

The best teacher-only compositional artifact is activation-center plus flux, tri-context MFA phone groups, one DBA prototype per unit. It reaches 89.5% validation and 85.0% heldout. This is below speech-only but close enough to provide complementary evidence. It is genuinely teacher-derived: phone units and boundaries come from offline TinyASR forced alignment/traces plus MFA pronunciation context, while runtime contains only explicit acoustic templates and no teacher/model/neural inference.

### Frozen hybrid Pure Blood runtime parity

The selected hybrid rule is deliberately small and explicit:

```text
combined(label) = 0.8 * zscore(speech whole-word DTW distance)
                + 0.2 * zscore(teacher-guided compositional DTW distance)
```

Row-wise z-normalization uses only the 50 in-vocabulary label scores for the same input. Teacher weight 0.2, teacher band 0/unbounded DTW, speech band 8, and rejection thresholds `max_distance=-2.2313933860290116`, `min_margin=0.005376337312517521` were selected on validation only and frozen before hybrid heldout evaluation.

Pure Blood runtime artifact `artifacts/rules-msw-distinct50-train80-hybrid.json` SHA256 `fe1d23dce0a28adf30181f09d8344df159953e58dcf2d597a0dc8e55623458a3`, 1,243,405 bytes, 50 speech templates + 50 teacher-guided composed templates. Runtime dependency declaration remains all false: no ML runtime, LLM, ONNX, Rust/Python ASR, network, teacher runtime, or required model files. Exact Pure Blood batch parity:

| split | raw correct/all | coverage | accepted correct/all | FA among accepted |
|---|---:|---:|---:|---:|
| validation | **92.0%** | 93.5% | 89.25% | 4.545% |
| heldout | **90.25%** | 91.0% | **86.0%** | **5.495%** |

Measured contribution over speech-only heldout raw 89.5% is +0.75 percentage points, while teacher-only is 85.0%. Thus the hybrid is a real but small teacher contribution, not dictionary expansion. Heldout 400-row batch recognition in the local Blood binary took 5.66 CPU seconds and peaked at 13,440 KiB RSS. Raw per-row outputs are in `results/msw-distinct50-train80-hybrid-blood-validation.jsonl` and `results/msw-distinct50-train80-hybrid-blood-heldout.jsonl`; summary machine-readable evidence is `results/msw-distinct50-train80-scaling-hybrid-summary.json`.

The isolated-word target is close but **not fully met**: accepted-correct/all exceeds 85%, coverage exceeds 85%, validation FA is below 5%, but heldout FA is 5.495%, narrowly missing the strict <5% gate. Therefore scaling beyond 50 words is not claimed as passed yet.

### Negative and boundary results that constrain the next iteration

- `trainall2` extra clips did not improve validation beyond train80.
- Teacher free-running transcripts on isolated MSW are often blank/multiword and exact-word accuracy was only 9.9%; forced alignment/activation traces, not free teacher text, are the useful supervision.
- Teacher-score curation of speech templates did not help: best70 90.0%, random70 90.5%, all 91.0% validation.
- Mel filterbank alone was 49.25% validation; simple feature fusion and oracle analysis did not yield a validated improvement.
- Duration modeling, score normalization/calibration and Fisher-weighted variants did not materially improve validation.
- Two/three prototype variants fragmented teacher evidence and were worse (87.5% versus 89.5%).
- Terminal/suffix-only rules were poor (terminal-only maximum 83.25%); final-unit alignment diagnostics for the systematic `который/которые` confusion did not separate validation rows. Some confusion may reflect genuine reduction/acoustic similarity in isolated speech, not just recognizer error.
- Confusions are concentrated in short/reduced or morphologically related forms: `может`, `который/которые`, `будет/более`, `страны/права`, `следует/сделать`.

### Causal normalization boundary narrowed

Validation comparison of explicit normalization modes:

| normalization | validation raw |
|---|---:|
| noncausal full-utterance UV | 91.0% |
| fixed train mean/std | 88.25% |
| causal cumulative mean + fixed train std | 90.0% |
| causal EMA mean alpha 0.05 + fixed train std | **90.75%** |

EMA causal cepstral mean normalization is fully causal and loses only one validation row versus noncausal UV. Pure Blood `frontend16.blood` now implements deterministic causal EMA normalization and tests prove causality. However, the frozen hybrid artifact above still uses UV because changing normalization changes all templates/scores; a causal artifact must be rebuilt and evaluated as a separate frozen experiment. Exact prefix caching under normalization remains mathematically constrained: cache reuse is exact only if normalization parameters are fixed or frozen, not if the whole prefix is repeatedly renormalized with changing statistics.

### Streaming hybrid is not yet a valid real-time recognizer

Hybrid batch accuracy does not transfer directly to streaming. In a 20 ms batch-stream validation simulation, hybrid streaming gave accepted final correct/all 66.25%, stable correct/all 60.75%, stable coverage 73.75%, and accepted-final FA 8.93%. Z-score distributions and completion ratios are not yet calibrated for partial inputs, and endpoint truncation/VAD interact with template duration. This is a negative result. The validated metrics in this section are batch isolated-word recognition only; no streaming quality gate is claimed for the hybrid artifact yet.

## 20. Immediate technical consequences

1. Do not scale to 100 words until heldout FA is brought below 5% without sacrificing accepted-correct/all, or the residual failure is proven irreducible with explicit pairwise/confusion evidence.
2. The next recognition-quality work should target discriminative confusion regions and rejection using validation-only sparse symbolic rules, not more independent template volume.
3. The next streaming work must separate endpoint correctness from recognizer scoring, use causal/fixed normalization consistently, and avoid rescoring all templates for every 20 ms prefix. Hybrid z-scoring needs streaming-specific validation.
4. FLEURS continuous work should extract token/phone statistics, context backoff and transition/duration constraints from the full 199-row traces, but compositional recognition must be treated as unproven until validation evidence improves.

## 21. Streaming hybrid endpoint milestone: pre-roll fixes segmentation, stable output becomes reliable

### Validation-selected streaming design freeze

The hybrid streaming runtime was changed after direct segmentation diagnostics showed that fixed-energy VAD, not the hybrid scorer, caused most streaming loss. Copying only the fixed-energy voiced interval dropped validation raw accuracy from about 92% batch to 78.75%; adding 50 ms pre-roll plus 50 ms post-voice context restored the same offline simulation to 92.0%. The runtime now keeps a bounded 50 ms causal pre-roll and includes up to 50 ms after the last voiced chunk before the relative-energy frontend trim. This is explicit buffering, not future audio beyond the emission time.

Other validation-selected streaming rules in frozen artifact `artifacts/rules-msw-distinct50-train80-hybrid.json` SHA256 `ca4a0a896016f5583c8b7827b0ec6e258a408391aea798c54ec4d95363eb7ec4`:

- partial recognition every 160 ms instead of every 80 ms;
- no stable commit from mid-word partials; stable output is emitted only from a provisional endpoint hypothesis after three consecutive 20 ms silent chunks;
- explicit duration rejection `input_frames/template_frames <= 1.7`;
- broadband-noise rejection when mean zero-crossing rate is above 0.45, in addition to the constant-spectrum and low-ZCR-spread guards;
- unchanged row-wise hybrid z-score rule and batch rejection thresholds.

Binary used for the measurements: `/tmp/tiny-rules-finalstream` SHA256 `1b9118915bb838b1b81016099ebcb46a3716d6fa19acd1f4cb858607b87a116b`. Dependency declaration remains all false for ML/LLM/ONNX/Rust ASR/Python ASR/network/teacher runtime/model-file requirement.

### Exact frozen batch and streaming results

Batch whole-utterance metrics are unchanged after the streaming guards:

| split | raw | coverage | accepted correct/all | FA among accepted |
|---|---:|---:|---:|---:|
| validation batch | 92.0% | 93.5% | 89.25% | 4.545% |
| heldout batch | 90.25% | 91.0% | 86.0% | 5.495% |

20 ms streaming simulation:

| split | final raw label | final coverage | final correct/all | final FA | stable coverage | stable correct/all | stable accuracy | word-end stable p50/p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| validation | 90.75% | 91.25% | 87.25% | 4.384% | 92.0% | 86.75% | 94.29% | 60/60 ms |
| heldout | **89.0%** | **91.5%** | **86.5%** | **5.464%** | **92.0%** | **85.75%** | **93.21%** | **60/60 ms** |

Thus the exact-speaker isolated-word streaming milestone now exceeds 85% stable correct/all and 80% stable coverage with reliable stable accuracy, and stable latency is far below 250 ms. The strict FA <5% gate still narrowly fails on heldout. Latency is measured against the deterministic fixed-energy last voiced chunk; 8/368 heldout stable events are negative under that estimate because an intra-word energy dip can trigger a provisional endpoint before the final low-energy coda. This is honest endpoint evidence, not microphone evidence.

CPU/RSS for 400 streaming rows: validation 24.66 CPU s / 27.87 CPU s heldout, peak RSS 14,208 KiB. Partial interval 160 ms preserved exactly the same final/stable quality as 80 ms while reducing events from 2,310 to 1,640 in validation; 320 ms reduced partial coverage without reliable CPU benefit, so 160 ms was selected. The main remaining CPU cost is repeated hybrid DTW over all templates at each partial.

### Negative controls and continuous-OOV boundary

Exact streaming negative-control artifact `results/rules-negative-controls-streaming.json` SHA256 `570d39a1dff23d782e8541967faad3c3a6423085a7e94212bed8bc440ff5662e`:

| input kind | rows with any accepted event | accepted final rows | accepted final events |
|---|---:|---:|---:|
| silence | 0/4 | 0/4 | 0 |
| pure tones | 0/10 | 0/10 | 0 |
| deterministic white noise | **0/36** | **0/36** | **0** |
| continuous Russian OOV | **50/50** | **36/50** | **116** |

Duration rejection reduced continuous-OOV final rows from 48/50 to 36/50 and partial events from 1,040 to 372 without measurable isolated-command cost, but the <5% continuous-OOV row target remains far unmet. This is still the central open safety failure of a closed isolated-word lexicon.

A validation tradeoff scan showed that enforcing continuous-OOV rows below 5% with simple distance/margin/duration rules would reduce isolated command coverage/correct-all to about 48.5/48.0%, so the target cannot be met by threshold tuning alone. Row-wise z-scoring is not the primary cause: fixed affine normalization had the same validation accuracy and, at matched coverage, slightly worse OOV tradeoff than row-wise normalization. The failure is acoustic/lexical overlap plus segmentation of continuous speech into word-like fragments.

### Pairwise confusion and template scaling negative results

Additional validation experiments did not solve the residual errors:

- speech-only two/four prototype clusters stayed at 91.0% validation and did not improve the validation-selected operating point; they are not adopted;
- terminal/suffix-only rules maxed at 83.25% validation and weighted terminal fusion did not improve the whole-word system;
- final-unit alignment diagnostics for `который/которые` did not separate validation rows, and simple final-window cepstral threshold rules trained on train speakers did not generalize beyond about chance/weak accuracy;
- the systematic pair may reflect real reduction/acoustic overlap in isolated casual speech rather than only a classifier defect.

Machine-readable evidence: `results/msw-distinct50-train80-hybrid-streaming-summary.json` SHA256 `aba5381eeac85d75dbbb43a78e922702dd56364b187f1d03fcd38c797be75bb1`, plus raw final batch/stream JSONL files with matching `final-batch`/`final-stream` names.

## 22. Context/duration rejection, causal frontend evidence, and the measured continuous-OOV boundary

### Validation-selected context/duration artifact

Artifact `artifacts/rules-msw-distinct50-train80-context-hybrid.json` SHA256 `b9d0bdcf9770be0527e55484ae90b8591db4109a8a7452bce6a4f7332c962101`, 1,244,444 bytes, is generated reproducibly by `scripts/build_context_gate_artifact.py` from the frozen hybrid artifact. It keeps the same 50 speech templates and 50 teacher-guided composite templates and changes only explicit acceptance logic:

- observed/template duration ratio must be in `0.6..1.7`;
- if the ratio is below `0.9`, acceptance requires either raw speech-DTW margin `>=0.3` or absolute distance `<=3.0`;
- leading silence below 240 ms requires raw speech-DTW distance `<=3.4`; longer leading silence permits `<=4.0`;
- raw speech margin must be at least `0.06`;
- row-wise hybrid z-scores still rank labels, but are no longer the primary rejection signal because row-wise normalization destroys absolute OOV evidence.

These constants were selected on validation only. The heldout evaluation below is reported as a Pareto/negative result, not as a passed scaling gate.

### Exact streamed isolated-word result

20 ms injected streaming, deterministic input timeline:

| split | final correct/all | final wrong/all | FA among accepted | stable correct coverage | first-stable accuracy | stable word-end p95 |
|---|---:|---:|---:|---:|---:|---:|
| validation | **85.75%** | **3.0%** | **3.38%** | **85.25%** | **96.06%** | 255 ms |
| heldout | 82.75% | 4.75% | 5.43% | 82.25% | 94.0% | **221 ms** |

Thus the validation operating point formally crosses 85% correct/all and <5% FA, but heldout does not: correct/all and coverage fall below 85%, and FA among accepted is slightly above 5%. The latency target is met on heldout but missed by 5 ms on validation at p95. This is not sufficient to scale to 100 words.

Machine-readable evidence: `results/msw-distinct50-context-gate-results.json` SHA256 `706e64aa22ddc27f27ac6386b089ad14171623b40edf98e42722d29fa89c153f`.

### Continuous-OOV failure remains dominant

For the same context/duration artifact on 88 continuous FLEURS validation rows:

- 42.05% rows have at least one accepted stable event;
- 35.23% rows have at least one accepted final event.

The stricter no-exact-token-overlap subset does not solve this; the errors are mostly acoustically word-like fragments/coarticulated words rather than exact transcript-token overlap. Teacher/speech agreement and teacher margins do not separate these false segments without sacrificing isolated correct coverage, because teacher-guided templates share similar MFCC/DTW failure modes.

A causal future-context diagnostic quantified the boundary. If output were delayed until 500 ms of following silence is confirmed, continuous validation rows with accepted stable/final events fall to 4.55%; at 300 ms the rate is still 9.09%, and at 200 ms 11.36%. A 300–500 ms confirmation window is incompatible with the stable word-end p95 <=250 ms requirement. Therefore continuous-OOV rejection cannot be solved by endpoint delay alone. This is a measured latency/OOV tradeoff, not a pass.

### Duration-compensation and multi-prototype negative evidence

The duration-shape rule improves validation precision but generalizes imperfectly: heldout correct/all dropped from 84.75% to 82.75% while row-level wrong accepts dropped from 6.25% to 4.75%. This is a Pareto tradeoff, not a solution.

A fresh exact-speaker speech-only experiment with two DBA prototypes per word used 100 templates. Validation raw remained 91.0%, validation accepted correct/all was 88.0%, but heldout raw fell to 87.75% and heldout accepted correct/all to 83.75% with FA 6.42% among accepted. More prototype volume did not improve generalization. This confirms the earlier negative scaling lesson: discrimination/rejection and compositional constraints matter more than adding independent templates.

### Fully causal frontend milestone and cascade CPU boundary

A causal speech-only artifact using causal EMA mean normalization and backward deltas exists at `artifacts/rules-msw-distinct50-train80-speech-ema.json` SHA256 `0ab43589e90b8a7860157b6ff21941c583e01ce7fc72022fa5e60abf51dbd960`. Backward deltas are causal (`x[t]-x[t-1]`) unlike centered deltas, so frames do not depend on future audio. Whole-file batch isolated-word results are strong: validation accepted correct/all 86.25%, coverage 90.75%, FA 4.96%; heldout accepted correct/all 85.25%, coverage 89.5%, FA 4.75%. In 20 ms streaming validation it reached stable correct/all 85.75%, stable coverage 92.25%, and final correct/all 87.0%. First heldout streaming evaluation: final correct/all 83.75%, wrong/all 3.5%, FA among accepted 4.01%, stable correct coverage 83.0%, first-stable accuracy 95.13%, stable word-end p95 215 ms. This establishes that fully causal normalization/frontend quality can be competitive for isolated commands, although streaming heldout correct/all remains below the 85% gate.

The same causal artifact is catastrophic on continuous FLEURS validation: 94.32% rows have an accepted stable event and 88.64% rows have an accepted final event. Thus causal EMA/backward-delta scores are not robust absolute OOV evidence even though isolated rejection looks good. The causal artifact is not a production replacement; continuous-OOV failure overrides the isolated-word batch gain. A separate stream-matched absolute-VAD causal experiment was also worse on continuous speech, confirming that segmentation/training distribution and normalization semantics must be controlled together.

A 5-dimensional prefix pre-score plus full-dimensional top-5 cascade was implemented in Pure Blood. Offline validation preserved exactly the same predictions/accuracy, and streaming validation quality was unchanged, but measured CPU improved only about 5%. DTW arithmetic is therefore not the dominant streaming cost; frontend copying/allocation, repeated sequence construction, hybrid scoring orchestration, and template traversal dominate. Exact-cutoff pruning also preserved outputs but did not materially reduce CPU. A true incremental DTW cache is still required, but it must preserve causality/normalization semantics rather than pretending that whole-utterance UV statistics are known incrementally.

### Immediate consequences

1. Do not scale beyond 50 words yet: heldout correct/all/FA gates remain unmet, and continuous OOV is far from safe.
2. The next quality improvement must be discriminative/compositional, not more prototypes or threshold-only tuning.
3. Continuous rejection requires explicit boundary/context/coarticulation constraints or a compositional pronunciation verifier; silence context alone cannot meet both latency and OOV targets.
4. Incremental CPU work should first reduce repeated allocation/vector copying and then implement causally valid incremental DTW state; low-dimensional cascade alone is insufficient.

## 23. Teacher-guided segmental verifier milestone: validation gates pass, heldout isolated gates pass, continuous heldout still fails

### Reproducible artifact and runtime boundary

Frozen artifact `artifacts/rules-msw-distinct50-train80-segmental-context-hybrid.json` SHA256 `0e787ce55a1dd49c71ad3a2c3bd7248cd875be5bcfed6824a707b56d7766ebb0`, 1,057,512 bytes, is generated by `scripts/build_segmental_verifier_artifact.py` from:

- the fully causal speech-only EMA/backward-delta artifact;
- teacher-guided whole-word composite templates previously extracted from exact constrained TDT forced alignment;
- 171 context-dependent phone units extracted offline from 4,000/4,000 licensed MSW train rows using activation-center-flux boundaries, MFA pronunciation context, canonical 8-frame prototypes, and explicit duration mean/std;
- validation-only explicit linear acceptance evidence over segmental cost, speech DTW distance/margin, duration ratio, causal voice activity, teacher-composite distance/margin, and teacher/speech agreement.

The segmental verifier is not a neural network and not a teacher fallback. It is explicit dynamic programming over a finite pronunciation chain with acoustic prototypes and duration penalties. It is still a verifier for an already hypothesized closed-set label, not yet a full open lexicon trie/WFST decoder.

Runtime dependency declaration remains exactly all false: no ML runtime, LLM, ONNX, Rust/Python ASR, network, teacher runtime, or required model files. Linux binary used for the frozen measurements: SHA256 `4cf292a45f972a5b1617136fb277d89b40ec95b1a5c6899e5d853f8b90e1fd9d`, 524,456 bytes.

Machine-readable summary: `results/msw-distinct50-segmental-context-hybrid-summary.json` SHA256 `d6732c604255e2cee0535778973f91fa3dd5e8e3067521690c7efad259b32d5a`. Raw event streams and energy-boundary evaluations are in the same directory.

### Exact isolated speaker-disjoint result, 20 ms injected streaming

Energy-derived boundary evaluation is used for latency; these are deterministic input-timeline positions and exclude wall-clock processing jitter.

| split | stable correct/all | stable wrong/all | first-stable accuracy | stable p95 word-end | final correct/all | final wrong/all |
|---|---:|---:|---:|---:|---:|---:|
| validation | **83.25%** | **2.25%** | **97.37%** | **249 ms** | **86.0%** | **3.0%** |
| heldout, locked | **80.5%** | **2.75%** | **96.70%** | **205 ms** | **85.5%** | **3.25%** |

Thus the isolated 50-word speaker-disjoint gates are now met on the untouched heldout rows: stable coverage at least 80%, stable p95 below 250 ms, final accepted-correct/all at least 85%, and wrong/false accepts below 5%. This still is a closed 50-word domain, not free Russian speech, and does not justify scaling while continuous OOV remains unsafe.

### Continuous Russian OOV result

Rows with any accepted event of the given type:

| split | stable rows | final rows | verdict |
|---|---:|---:|---|
| FLEURS continuous validation | **2.27%** | **2.27%** | union stable/final 3.41%, any accepted row incl. partial 4.55%; passes the <5% validation target |
| FLEURS continuous heldout | **8.70%** | **5.80%** | union stable/final 8.70%, any accepted row incl. partial 11.59%; fails the <5% heldout target |

The validation/heldout gap is small in absolute rows but decisive. Continuous OOV therefore remains the central unsolved safety problem. The residual false accepts include acoustically word-like fragments at utterance onset after leading silence; causal prior-activity context cannot reject them because there is no prior speech. Future speech often starts within 20–60 ms, but using enough future silence to reject those cases conflicts with the 250 ms stable-latency requirement. This is a real boundary/causality constraint, not a threshold tuning detail.

A subchunk 10 ms peak-energy VAD experiment slightly improved isolated validation but did not reduce continuous false-accept rows and cost more CPU, so it was not adopted. Lowering the stable logit threshold to 0.8 was validation-selected because it improved stable correct coverage 82.0→83.25% at unchanged continuous-validation row rate; threshold 0.5 increased continuous stable rows to 5.68%, so it was rejected. Heldout was not used for this selection.

### Streaming implementation and CPU improvements

Three implementation defects/inefficiencies were fixed without changing the symbolic model class:

1. The segmental cost was missing the same cepstral lifter weights used by whole-word DTW. After fixing this, Blood runtime scores matched the offline Python extraction instead of being systematically about +0.3 worse.
2. The artifact builder accidentally omitted validated streaming-control keys. Default mid-word partial stable emission was therefore re-enabled. Copying `stable_partial_enabled=false`, 160 ms partial interval, and endpoint-stability controls into the artifact restored the intended design and improved both reliability and OOV behavior.
3. Streaming hybrid recognition now reuses incrementally computed base FFT/frontend frames for teacher-composite and segmental scoring instead of recomputing FFT/features from raw PCM at every partial/endpoint. Cheap speech-only partials are used because hybrid partials cannot affect endpoint-generated stable/final decisions; validation stable/final event streams were byte-identical while CPU decreased.

Accelerated 400-row validation streaming CPU went from about 22.7 CPU s before these changes to **8.44 CPU s**, peak RSS 14,208 KiB in the final lint-clean binary. Continuous validation CPU is **44.51 CPU s**, peak RSS 11,392 KiB; continuous heldout **37.36 CPU s**, peak RSS 11,136 KiB. Batch CPU varied by roughly 10% under concurrent load, but event streams were byte-identical. DTW is still re-scored over templates for each endpoint/prefix; a causally valid incremental DTW cache remains unfinished because current trimming/normalization semantics include whole-segment operations.

### Paired teacher CPU comparison, limited scope

Research-only upstream teacher benchmark on the same 400 MSW validation clips, sequential accelerated file mode, beam 1, threads 1, model-load time excluded: **26.67 CPU s**, 0.066675 CPU s per audio second, peak RSS 67,072 KiB. The Pure Blood injected streaming runtime used **8.44 CPU s**, 0.0211 CPU s per audio second, peak RSS 14,208 KiB. Ratio: **3.16x lower CPU** in this paired accelerated scope.

This comparison is useful but limited: the teacher is open-vocabulary neural file transcription with punctuation/VAD machinery, while the rules runtime is a closed 50-word symbolic streaming recognizer. It is not a paced-live teacher comparison and not open-domain parity. Teacher exact target-word containment was only 55.25% under this strict isolated-word beam1 setup because the open-vocabulary teacher often emitted multiword or blank hypotheses; this confirms why forced-alignment traces rather than free teacher transcripts are the useful supervision.

### Metal reference audit integration

`METAL_REFERENCE.md` documents the pinned `mahimairaja/tinyasr.blood` reference at `4bb8cb6bc3c6c031d87e17141e7be017ef6de11a`, including license/attribution, file/function map, Russian TZF incompatibilities, allowed offline oracle uses, and forbidden runtime uses. The key conclusion is unchanged: it is neural inference, not rule extraction. It can inform buffer management and offline trace tooling, but cannot replace the teacher or enter the final rules runtime. The hard decoder row limit/vocab mismatch and missing Russian LSTM correction path mean it is not currently an exact Russian teacher oracle.

### Current gate decision

Do **not** scale to 100 words yet. Isolated-word evidence now meets the frozen gates, but continuous heldout OOV is still above 5%. Next work must improve compositional/boundary evidence rather than add templates: better phone/unit prototypes with dynamic features, explicit silence/OOV competing states, coarticulation-aware edges, and eventually lexicon trie/WFST decoding rather than label-conditioned verification alone.

## 24. Boundary-shape continuous rejection milestone: isolated and continuous heldout gates pass

### Artifact, rules, and provenance

Frozen artifact `artifacts/rules-msw-distinct50-train80-boundary-shape.json` SHA256 `4fe953991412ea56d8d4af5e00f6aaff6bcc2cee308ce4aec94eef90b658ffc4`, 1,290,496 bytes, is generated reproducibly by:

1. `scripts/build_fleurs_continuous_context_units.py`: exact TDT forced-alignment traces on licensed FLEURS train continuous speech, MFA pronunciations, cross-word context keys (`<c>`), sentence-edge keys, and activation-center-flux boundaries. It produced 195/199 usable train rows, 2,875 extracted units, and 171 retained unit types after coverage filtering; four rows with unusable/missing pronunciation evidence were skipped. Artifact `artifacts/fleurs-continuous-context-units.json` SHA256 `d1ed5211d6c9392b3bfc243c2e58c5ecd8fa29b22a4b846d514ed0c2bb2701bc`.
2. `scripts/add_continuous_boundary_scoring.py`: combines the continuous units with the isolated phone-chain verifier. For every label it prefers exact cross-word context, then edge backoff, then context-independent units, then isolated word-boundary units. The final artifact exposes explicit `segmental_unit_keys` and `continuous_unit_keys` so the acoustic unit inventory is machine-inspectable rather than hidden.
3. `scripts/fit_continuous_rejection_rules.py`: fits one explicit linear acceptance rule on train only. Positive examples are correct isolated endpoint hypotheses; negative examples are wrong isolated hypotheses plus all continuous-train endpoint hypotheses. No heldout rows are used in fitting. Final threshold 0.0, stable threshold 0.5, stable endpoint confirmation 2 silent 20 ms chunks.

The rule has 20 explicit features: capped segmental cost, speech DTW distance/margin, duration ratio, causal prior activity, input/template frames, teacher-guided whole-word distance/margin/agreement, long-window prior activity, leading silence, hybrid distance/margin, continuous-context verifier cost and continuous-minus-isolated delta, plus four waveform-boundary shape measurements. The boundary shape measurements are normalized onset/offset log-energy ratios and slopes computed directly from PCM; they require no teacher and no neural inference. Runtime remains finite symbolic dynamic programming plus explicit linear arithmetic.

A runtime implementation bug was found during validation: feature-vector assembly used exact length equality for the 14- and 16-feature blocks, so a 20-feature artifact omitted the intervening continuous/context features and trapped with a bounds error. This was fixed to cumulative `>=14`/`>=16` assembly before all reported final measurements. The bug never changed the frozen artifact or offline fit; it was a Blood runtime plumbing error caught by the first full streaming run.

Train fit at the frozen threshold: 3,528/3,996 correct isolated rows (88.27%), 117 wrong rows (2.93%), and 3/199 continuous rows (1.51%) with accepted final hypotheses. Training numbers are optimization diagnostics only, not quality claims.

### Exact validation result, 20 ms injected streaming

Machine-readable summary `results/msw-distinct50-boundary-shape-summary.json` SHA256 `96d5072e6caa7dcc1e456e96fdbc8e16c3651da3d00bb219b7063d367543e37a`; raw event hashes are in `results/msw-distinct50-boundary-shape-result-hashes.txt`.

MSW 50-word validation, 400 rows, energy-derived input-timeline latency:

- stable correct/all **85.25%**; stable wrong/all **4.75%**; first-stable accuracy **94.72%**;
- stable word-end p95 **225 ms**; final correct/all **86.5%**;
- FLEURS continuous validation accepted rows: **0/88 = 0%** for stable, final, union stable/final, and any accepted event.

This satisfies the validation targets simultaneously, including continuous OOV below 5%.

### Locked speaker-disjoint heldout result

Heldout was evaluated once after validation selection; it was not used for threshold tuning.

MSW 50-word heldout, 400 rows:

- stable correct/all **85.0%**; stable wrong/all **3.5%**; first-stable accuracy **96.05%**;
- stable word-end p95 **175 ms**; final correct/all **86.25%**; unknown/rejected final rows **9.75%**;
- FLEURS continuous heldout accepted rows: **2/69 = 2.90%** for stable, final, and union stable/final. Both false accepts were labeled `страны` (`ru-0291-1638`, `ru-0326-1638`). No additional accepted partial rows occurred.

Thus the frozen gates are now met on untouched speaker-disjoint isolated data and continuous Russian OOV data: stable coverage >=80%, stable p95 <=250 ms, final correct/all >=85%, wrong/false accepts <5%, and continuous accepted rows <5%. This is still a closed 50-word command recognizer; the continuous test measures hallucination rejection, not continuous transcription.

Negative controls on the exact final binary/artifact: **100/100 rows had zero accepted partial/stable/final events** across 50 synthetic continuous-Russian OOV rows, 4 silence rows, 10 tone rows, and 36 white-noise rows. Tones remain controls only and are not speech evidence.

### Ablations and what actually helped

Validation-only feature ablations are in `results/msw-distinct50-boundary-shape-ablation-summary.json`:

- 14 features (whole-word/context evidence) could reach 84–86.5% correct with low continuous rows only at strict operating points, but wrong isolated rows remained material.
- 16 features adding teacher-guided continuous-context phone-unit competition gave a small positive improvement in train/validation rejection. The effect is real but not dominant.
- 20 features adding explicit waveform boundary onset/offset shape gave the largest reduction in continuous hallucinations. On the final frozen validation configuration it eliminates continuous false accepts while preserving >=85% stable coverage, and this generalized to 2.9% heldout continuous rows.

This is evidence for compositional/boundary-aware rules, not merely adding more templates. The continuous verifier is still label-conditioned verification rather than a full lexicon trie/WFST decoder.

### CPU and memory

Local lint-clean Linux binary used for final measurements: SHA256 `f5fbfddef30a7a2505748dec20fa72317840831345ac832e358ee101c09d5723`, 534,696 bytes. Runtime dependency declaration remains exactly all false for ML runtime, LLM, ONNX, Rust/Python ASR, network, teacher runtime, and required model files.

Accelerated 20 ms injected validation CPU:

- isolated 400 rows: **8.28 CPU s**, peak RSS **14,720 KiB**;
- continuous 88 rows: **76.35 CPU s**, peak RSS **11,904 KiB**.

The isolated validation teacher comparison remains **26.67 CPU s** versus **8.28 CPU s**, or **3.22x lower CPU**, in the same limited accelerated paired scope. Continuous CPU increased versus the previous isolated-only verifier because two explicit phone-chain DPs are evaluated for endpoints; reducing this without weakening OOV rejection is now the main CPU target. The continuous rows are long multiword utterances, so this is not directly comparable to isolated-row CPU.

### Fresh 30-minute wall-clock paced soak

`results/msw-distinct50-boundary-shape-paced-stdin-soak.json` is a fresh exact-artifact/exact-binary paced stdin run completed after the final validation. It injected 1,500 licensed heldout rows with 200 ms gaps over **1,800.004 wall seconds** using 20 ms chunks. The process exited 0, emitted a final/unknown event in every row window (**1,500/1,500 covered**, 1,508 final/unknown events total, 8 extra segmentations), had **0 missing final rows**, used **93.44 CPU seconds** (**0.0519 CPU/audio-second**), and peaked at **6,208 KiB RSS**. Event SHA256 `4359ccd50f56e4bc27edd22201c3c57c031cded403a8385e1279e22044e52ad7`.

This is wall-clock no-loss/backpressure evidence, not accuracy evidence: because rows were injected back-to-back with only short gaps, the strict endpoint rule emitted only one stable event. It does not claim microphone capture, continuous recognition quality, or stable-output coverage.

### Gate decision and next step

The 50-word frozen milestone now passes both isolated and continuous heldout safety gates. Scaling preparation to 100 real spoken words is justified, but scaling itself is not claimed in this milestone. Before/while scaling, the next work is:

1. reduce duplicate isolated/continuous phone-chain DP work with bounded incremental state or a unified lexicon trie;
2. analyze the two residual `страны` continuous false accepts and harden boundary/coarticulation evidence without heldout tuning;
3. build the actual pronunciation trie/WFST decoder, because the current compositional evidence still verifies a closed-set hypothesis rather than freely decoding continuous speech.

## 25. Hundred-word scaling and waveform→symbolic bridge boundary

### Expanded exact-speaker corpus and data-scaling result

`data/msw-ru-100-alltrain-manifest.jsonl` expands the same locked 100-word MSW benchmark from 80 train rows/word to all usable exact-speaker train rows while preserving validation and heldout row IDs/order byte-for-byte. It contains **15,370 rows**: 13,770 train rows from **617 exact speakers**, plus the unchanged 800 validation and 800 heldout rows. Provenance and speaker-disjoint checks are in `data/msw-ru-100-alltrain-provenance.json`; audio remains a local licensed research cache and is not vendored.

Validation-only scaling result:

| system | validation raw | validation top5 | best teacher-combination diagnostic |
|---|---:|---:|---:|
| alltrain speech-only variance DTW, 1 prototype/word | **76.625%** | 93.375% | **78.375%** |
| 2 prototypes/word | 76.125% | 93.625% | 78.0% |
| 3 prototypes/word | 76.375% | 93.875% | 77.875% |

Thus a **5.75x increase in train rows** produced only about a 1–2 percentage-point improvement over the train80 system. Exact exemplar nearest-neighbour control was worse than averaged prototypes: 52.875% with 20 speaker-diverse exemplars/word versus 76.625% for variance-weighted DBA prototypes. This is evidence that the bottleneck is no longer simple train-template count.

Duration-conditioned prototypes gave a small validation gain (best edge 0.25 s: speech 77.75%, combined about 78.625%) but fast rows below 0.18 s remained weak (about 55.1%). Adaptive avg1/avg2 selection was negative (best about 76.25%, below the fixed avg2 baseline). Train-outlier filtering was monotonically negative. Score-level logistic reranking reached at most 77.5%; deeper score trees overfit.

### Teacher-aligned token pieces versus proportional phone groups

A direct comparison tested whether the proportional BPE-piece→MFA-phone partition was the compositional bottleneck. On train80, exact teacher-aligned BPE piece units scored:

| unit/context scheme | validation raw |
|---|---:|
| pieces, context-independent | 55.0% |
| pieces, position context | 61.625% |
| pieces, tri-context | **69.125%** |

The corresponding train80 phone-group compositional result was about 62.875%, so exact teacher symbols were substantially better with scarce data. With alltrain extraction the gap mostly closed:

- phone-group compositional artifact `artifacts/rules-msw100-alltrain-teacher-compositional.json`, SHA256 `35166bfd3f4f61ea9497e69c896370b0e7fdce5be1c37e9a5c7cd58804d578c8`: validation raw **70.375%** in its builder result (70.25% in the later re-evaluation);
- exact piece compositional artifact `artifacts/rules-msw100-alltrain-pieces-compositional.json`, SHA256 `e3836792c01f4d4fb6a7cb1aa86fe2040345da83f30c530b8215cc7efa823a6d`: validation raw **71.25%** builder result / 71.125% re-evaluation.

Piece units are therefore the better representation but only marginally after data scaling. Three-way score fusion of causal whole-word DTW + phone composites + piece composites did **not** exceed the existing 78.375% validation combination; their errors are highly correlated. This is a positive representational result but not a sufficient accuracy improvement.

### Hidden ceiling and corrected bridge evidence

The teacher hidden representation itself is highly separable on the same speaker-disjoint validation task. Fixed segment statistics over offline teacher encoder outputs gave approximately **85.375%** nearest-centroid validation accuracy and **92.875–93.0%** explicit linear diagnostic accuracy. This proves that the acoustic task is separable in the teacher representation; it does not prove that representation is reachable from non-neural DSP.

An initial hidden-frame regression diagnostic was methodologically invalid because it paired 25 Hz encoder outputs with 100 Hz DSP frames without the 4x rate conversion and trim offset. That result was corrected and superseded. Correct alignment uses the same `output_frame * 4 + offset - trim_start` mapping as teacher rule extraction. Even after correction, direct local linear regression remained weak:

| input context | validation cosine | validation R²-like |
|---|---:|---:|
| 200 ms past, zero lookahead | 0.569 | 0.115 |
| 200 ms past + 100 ms future | 0.548–0.549 | 0.115 |
| 300 ms past + 100 ms future | **0.607** | **0.136** |
| 200 ms past + 200 ms future | 0.531 | 0.133 |

Offset sweeps preferred earlier alignments but also changed edge-frame sample composition, so they are diagnostics rather than proof of an exact timestamp. The robust conclusion is that local explicit DSP windows linearly explain only a small fraction of teacher hidden variance.

A controlled linear recurrence experiment tested the missing long-memory integration hypothesis. It fit `h[t] ≈ A h[t-1] + B x[t]` from explicit DSP input `x[t]` and teacher hidden state `h[t-1]`. Teacher-forced one-step prediction looked deceptively strong (validation cosine about 0.942, R² about 0.875), but the h-only control already had essentially the same score; adding DSP improved teacher-forced R² by only about 0.0003. Free-running rollout from zero state failed:

| recurrence/input | rollout cosine | rollout R²-like | nearest-centroid validation |
|---|---:|---:|---:|
| full input, alpha 100 | 0.231 | -0.356 | 8.0% |
| zeroed DSP input, alpha 100 | 0.190 | -0.509 | 4.875% |
| full input, alpha 10000 | **0.318** | **-0.094** | **8.0%** |
| zeroed DSP input, alpha 10000 | 0.258 | -0.146 | 5.0% |

The input does contribute something over zeroed input, but the explicit linear recurrence is dominated by copy dynamics and is not a viable bridge. This is now the clearest measured mathematical boundary: teacher hidden states integrate long nonlinear contextual information that neither local linear regression nor a simple explicit linear recurrence can reconstruct from the current DSP features.

### Sparse/direct symbolic classifier controls

Several direct waveform/DSP→symbolic-state approximations were evaluated validation-only:

- fixed whole-word segment statistics: linear logistic validation **67.125%**, ridge 51.25%, shallow trees 32–34%;
- fixed-length resampled whole-word sequences: logistic validation **67.0%** at 20 frames and 64.625% at 30 frames, ridge about 53%, tree16 33.375%;
- teacher-aligned unit-segment classification: logistic **39.1%** per unit but only **14.6%** of rows had all oracle-boundary units correct; random forest reached 40.8% despite near-100% train accuracy;
- context-independent or edge-collapsed units did not improve over full tri-context units;
- frame-level exact decision trees were much worse: depth8 about 5–7% frame accuracy, depth12 7.1%, and depth20 only 6.3% validation despite 52.4% train accuracy, showing severe overfitting rather than a sparse rule solution;
- naive teacher-hidden KMeans latent-state compositional templates reached only 13.0%/18.875%/**22.25%** for K=32/64/128. Hidden clusters were dominated by common positional/blank-like states and did not form reliable acoustic phone units.

These are negative results, but they are informative: simple fixed statistics, sparse local trees, and naive hidden clustering are not enough. Elastic sequence alignment in the existing DTW rules remains stronger than those direct classifiers.

### Explicit spectral-feature controls

Classical explicit feature enrichments were also negative or insufficient:

- LPC/formant trajectories: best validation raw **74.625%** at scale 0.25, slightly below the speech baseline; stronger formant weights degraded accuracy;
- variance-weighted causal log-mel/whitened-mel: best raw **73.0%** (`white0.01` + backward delta), still below cepstral variance DTW, and best teacher combination about 76.625%;
- spectral scalars/bands/flatness/flux additions from the earlier sweep did not improve the hybrid combination beyond baseline.

These results do not rule out better hand-designed DSP, but they reject the easy hypothesis that simply adding conventional spectral detail closes the hidden/DSP gap.

### Current hundred-word interpretation

The untouched heldout set remains unevaluated for the 100-word system. Current validation evidence says:

1. the task is separable in the teacher encoder representation;
2. exact teacher token alignment is better than proportional phone mapping, especially with scarce data;
3. scaling real licensed train audio helps only modestly;
4. neither direct linear hidden regression nor simple recurrent linearization provides a usable waveform→hidden bridge;
5. sparse frame/unit trees, fixed sequence classifiers, exact exemplars, naive latent clusters, and ordinary spectral additions are all insufficient;
6. residual errors are dominated by diffuse short-word and morphological-ending confusions (`который/которые`, `эта/это`, `была/было`, final vowel/consonant alternations), not by a few fixable pairwise outliers.

Therefore 100-word scaling is still **not** claimed. Uniform temporal end-weighting was already tested and is a clear negative: weight 1 reproduced 76.625%/78.375% raw/combined, while 1.5x/2x/4x weights reduced accuracy monotonically (for example 2x last-30% weighting fell to 73.0% raw). This means naive emphasis destroys useful whole-word evidence; any ending rule must be selective/alignment-aware rather than a global temporal weight. The next validation-only hypotheses are explicit final-unit verification using exact piece alignment and a real lexicon trie/WFST that uses piece-level transition/duration/rejection constraints rather than concatenating static prototypes. All diagnostic scripts preserved for these experiments are under `scripts/diagnostics/`; they are offline research code and are not runtime dependencies.

## 26. First exact lexicon trie, continuous-OOV boundary, and corrected nonlinear bridge

### Generalized lexicon-trie DTW/Viterbi diagnostic

`scripts/diagnostics/test_lexicon_trie_decoder100.py` implements the first structural exact lexicon-trie decoder rather than a label-conditioned concatenation verifier. It builds a trie over exact teacher-piece unit sequences and performs generalized DTW dynamic programming over `(input frame, trie state)` with three explicit moves:

1. input repetition/self-loop,
2. simultaneous input+template progress,
3. template compression at the same input frame.

Ascending trie/state order is topological for this recurrence, so the decoder is exact for the implemented graph rather than a beam approximation. The first HMM-like version scored only 32–39% because it forced one input frame per template state; measured template paths average 44.68 frames while inputs average 29.8 frames, making fast speech impossible. Adding the same-row compression move raised isolated validation accuracy to **70.875%** (top5 88.875%). This is close to the independently concatenated piece-unit score (71.125%) and confirms that the implementation is structurally meaningful, but it is still below whole-word variance DTW. Duration/transition penalties were nearly neutral: best validation 71.125% at a small progress penalty, only +0.25pp over the unpenalized trie. Fusion with the existing hybrid score peaked at **78.625%** validation, only +0.25pp over the existing 78.375% combination. Thus the exact trie is a necessary decoder substrate, not yet an accuracy breakthrough.

### Continuous free-start trie OOV result

`scripts/diagnostics/test_continuous_trie_oov100.py` extends the same trie to continuous FLEURS speech with a free lexical restart at every frame. This experiment is deliberately unfavorable: it asks whether the lexicon alone can avoid hallucinating closed-set words in unrestricted open speech. It cannot. Without blank/filler scoring, continuous rows almost always contain some chance segment whose normalized cost overlaps the isolated-word operating range:

- at the isolated 85% best-score quantile, **69/69 (100%)** continuous heldout rows had an accepted lexical match;
- using the isolated median margin as an additional gate reduced continuous accepted rows to **8/69 (11.6%)**, but isolated coverage collapsed to **47.875%** and correct/all to **45.75%**;
- higher coverage operating points again accepted nearly all continuous rows.

This is a rigorous negative result. It proves that boundary detection plus margin gating is not sufficient for a continuous closed lexicon. The missing component is a genuine competing blank/silence/filler path with transition and insertion costs, ideally a phonotactic filler model constrained by teacher-derived piece transitions. Until that exists, continuous trie decoding cannot satisfy the <5% OOV false-accept gate with high command coverage. This also clarifies why the current production-like streaming rules use endpoint-specific verification rather than free continuous lexical decoding.

### Corrected nonlinear waveform→pseudo-hidden bridge

After fixing the 25 Hz→100 Hz alignment bug, direct frame regression was re-evaluated with a ±100 ms explicit DSP context window around each encoder frame. The corrected baseline is much stronger than the invalid first experiment but still far below teacher-hidden separability:

| bridge/target representation | validation frame cosine | validation word diagnostic |
|---|---:|---:|
| linear ridge DSP→PCA32 hidden | 0.332 | **65.69%** |
| explicit degree-2 polynomial over PCA32(DSP context) | **0.458** | **72.24%** |
| MLP research ceiling, not runtime-eligible | 0.470 | 71.55% |
| true teacher PCA32 hidden oracle | — | **92.41%** |

The important positive result is that a finite explicit algebraic nonlinear map — PCA projection, all degree-2 monomials, and fixed linear coefficients — nearly matches the nonlinear neural research ceiling for this frame-wise formulation. This is not a hidden neural network and contains no recurrent state or matrix-weight inference beyond explicit multiply/add rules, but it is still a dense learned formula and therefore must be sparsified/audited before being called a final Pure Blood rule. The large residual oracle gap (about 20pp) means frame-wise memoryless regression does not capture enough long contextual/recurrent structure.

The same corrected experiment exposed a coverage flaw: strict context-edge dropping left only 5,781 of 8,000 train rows, deleting some short-word labels entirely. Edge-clamped replication is therefore required for any runtime-shaped bridge evaluation. With edge clamping and all 8,000 train rows, explicit DBA/DTW decoding in pseudo-hidden space scored only **52.375%** validation (top5 74.375%), versus **76.875%** (top5 88.25%) for true teacher-hidden oracle sequences. Fisher weighting of hidden dimensions improved both sides — pseudo to **54.25%** and oracle to **79.875%** — but preserved a 25.6pp representation gap. Fusion with ordinary acoustic DTW reached **77.125%** with Fisher-weighted pseudo-hidden evidence versus 75.875% for the acoustic baseline alone, while the true-hidden oracle fusion ceiling was **84.625%**. This quantifies the value of a perfect bridge and simultaneously shows that the current bridge is far from sufficient.

A context sweep gave an important negative streaming result. Symmetric ±100 ms input context produced the best pseudo-hidden DTW validation (52.375%). Longer windows increased frame-wise cosine similarity (up to 0.553 at 400 ms past + 100 ms future) but monotonically reduced word-level DTW accuracy to 45.125%, indicating that regression accuracy is dominated by non-discriminative contextual/positional hidden components. Past-only causal windows were much worse: 40.875% with 200 ms past and 39.0% with 300 ms past. Reducing input PCA dimensionality from 32 to 16 also degraded accuracy (43.5%). Therefore the current memoryless bridge is not close to a streaming-usable symbolic state extractor, even though its finite quadratic form is encouraging as a mathematical extraction target.

## 27. Full alltrain extraction and correctly segmented symbolic posteriors

### Full exact-speaker teacher activation extraction

The full alltrain activation extraction completed successfully: **13,770/13,770 train rows, 0 errors**, beam 1, production model unchanged, model SHA256 `78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69`. The research trace directory is about 7.8 GiB and is not vendored. This provides the intended 617-speaker exact-disjoint supervision set for bridge experiments.

Scaling the pseudo-hidden bridge to alltrain produced only a small gain: Fisher-weighted pseudo-hidden DTW improved from 54.25% to **55.75%**, while the true-hidden oracle improved from 79.875% to **80.625%**. The representation gap therefore remains about 25pp and is not explained by train-row count. The alltrain true-hidden oracle fusion ceiling is **86.0%** validation; the actual pseudo-hidden fusion is only **77.375%**. This is the clearest quantitative measure of how much accuracy a perfect hidden bridge could unlock — and how far the current one remains.

### TDT durations are not acoustic durations

A direct frame classifier trained with TDT event `frame/duration` as if they were acoustic token intervals reached 29.5% frame accuracy across 168 pieces, but that supervision is methodologically invalid: forced TDT durations are transition skips, often only 1–4 encoder frames (10–40 ms), while the acoustic units in activation/flux segmentation cover most of a 300–600 ms word. This confirms the explicit warning that token duration must not be equated with acoustic duration. The 29.5% number is therefore retained only as a warning/control, not as evidence of a valid symbolic bridge.

The corrected supervision uses activation-center boundaries refined by deterministic spectral flux (`activation-center-flux`). This produces real 10 ms acoustic feature intervals: 35,035 train segments, 612,651 supervised frames, mean segment length 17.49 frames. Frame-level hard classification remains difficult (**13.1%** across 168 context-independent pieces), reflecting coarticulation and uncertain boundaries, but sequence-level evidence is much stronger than hard frame accuracy suggests.

### Tri-context symbolic posterior breakthrough

The current best offline symbolic bridge uses:

1. the existing explicit 15-dimensional cepstral/energy/zcr frontend;
2. a ±100 ms context window (21 frames, 315 input dimensions);
3. PCA compression and all degree-2 monomials;
4. fixed ridge-regression coefficients targeting exact teacher-derived tri-context piece units;
5. generalized DTW decoding over exact lexicon unit sequences.

This is finite explicit algebra, not a neural network, but it is still a dense learned formula and is not yet accepted as final Pure Blood rule form. Validation-only scaling results:

| target/input | validation raw | validation top5 |
|---|---:|---:|
| context-independent pieces, PCA32 | 56.5% | 79.875% |
| context-independent pieces, PCA64 | 63.5% | 86.125% |
| tri-context units, PCA32 | 59.25% | 83.5% |
| tri-context units, PCA64 | 66.5% | 88.125% |
| tri-context units, PCA64, class-balanced frames | **68.25%** | **88.75%** |

Class-balanced frame sampling is therefore beneficial, while naive use of more natural-duration-dominated frames is not automatically better. PCA64 is currently the sweet spot; an initial PCA96 covariance experiment was invalid because it accidentally omitted the intercept term, so high-dimensional results are being rerun with an explicit bias column before interpretation.

The balanced tri-context posterior is complementary to whole-word DTW: speech-only and symbolic-only agree on 60.75% of validation rows, speech alone rescues 15.875%, symbolic alone rescues 5.75%, and their union would be **82.375%**. In fixed score fusion with speech DTW, teacher-composite rules, exact trie evidence, and pseudo-hidden evidence, validation reached **80.75%** (best tuples around 0.4–0.5 speech, 0.1 comp, 0.2–0.25 trie, 0.05–0.1 hidden, 0.1–0.15 symbolic). This is still a validation research ceiling, not a heldout claim or runtime implementation. A simple explicit log-duration penalty adds at most about 0.125pp at this operating point.

Sparsification is a negative legibility result: retaining the largest 50% of coefficients preserves accuracy (66.625% versus 66.5% dense), but retaining only the largest 25% drops to 63.25%. Thus the useful information is distributed across many coefficients rather than a small sparse rule set. Before any production use, the map must either be justified as transparent finite algebra with a complete machine-readable coefficient artifact or further distilled into genuinely sparse symbolic rules.

Important compositional caveat: exact tri-context units can be word-specific in a closed 100-word lexicon, so this result does not yet prove general compositional recognition of unseen words. It does prove that teacher-derived symbolic posterior evidence carries complementary acoustic information for the residual morphological/short-word errors.

### Corrected high-dimensional and segmental-duration controls

The initial PCA96/full-frame covariance controls were invalid because the manual covariance solver omitted the intercept. After adding an explicit bias column, PCA96 still scored only **63.75%** validation (top5 86.375%), below the PCA64 balanced result. Thus PCA96 is a real negative result, not merely an implementation artifact; PCA64 remains the current sweet spot. The even larger PCA128 run was stopped after this was established because it was expensive and there was no evidence that increasing dimensionality was the limiting factor.

A separate explicit segmental decoder used teacher-derived log-duration distributions for every tri-context unit and a true segmentation DP rather than frame-level elastic DTW. Mean-emission segmentation was poor (best 52.25%), while square-root-length-normalized emission improved to **63.25%** at duration weight 0.5. Stronger duration weights reduced accuracy, and all segmental variants remained below the 68.25% frame-DTW posterior decoder. This is an important negative result: adding explicit acoustic duration constraints alone does not solve the bridge; uncertain posterior frames and segmentation boundaries dominate. It also means duration modeling cannot yet be cited as the missing piece that closes the remaining accuracy gap.

### Calibration is part of the symbolic decoder

A replication attempt exposed a methodological error in several first-pass controls: class-output mean/std calibration was computed from the first 50,000 natural frames rather than the same balanced training sample used for regression. Because frame order is dominated by frequent units and early rows, this is not a representative calibration sample and cost about 8pp validation accuracy. After correction, the balanced tri64 baseline replicated at **68.625%** (top5 89.0%). Ridge alpha from 1 through 100 produced no meaningful difference, so regularization strength is not the current bottleneck. Balanced context-independent piece targets improved to **65.125%** but remain below tri-context targets.

Calibration itself is decisive. Raw regression outputs scored only 62.375%; subtracting class means without variance scaling scored 62.5%; dividing by class standard deviations while preserving offsets scored **68.5%**; full mean/std standardization scored 68.25%. Thus the learned class offsets carry useful prior/evidence information and should not be removed, while per-class scale calibration is necessary. Temporal smoothing did not improve accuracy (best causal two-frame smoothing +0.25pp, within noise), and clipping/softmax transformations did not materially improve decoding; positive-only evidence reached 68.5% but did not improve score fusion.

Corrected controls also show that center-only training is not better: training on central 75%/61% of segment frames scored 67.0%/67.875%, below the all-frame baseline. Boundary/transition frames are therefore useful sequence evidence rather than merely label noise. Explicit delta/acceleration augmentation cannot add information when those values are linear combinations of the already present fixed context window; as expected, corrected results were essentially invariant or slightly worse (67.25%). This negative should not be interpreted as evidence that temporal dynamics are useless — only that re-encoding linearly dependent dynamics does not expand the quadratic model class.

Several plausible next controls were also negative. Heuristic soft crossfades at teacher/flux segment boundaries produced 67.875–68.25%, no better than the hard-target replica; uniform label smoothing did not help. Adding explicit word-relative position features reached 68.5%, essentially the baseline. Wide 40-band/13-cep input reached 68.125%, and mean-only CMVN reached 68.5% (top5 90.125%), both close to but not above the 68.625% baseline. Thus the result is robust to modest frontend/normalization changes, and the earlier apparent wide/CMVN collapse was mostly the calibration bug. A multiscale encoder-like input with coarse ±200–400 ms averages and whole-utterance mean/std was clearly worse (61.625% full / 62.5% causal), so simply adding long global context does not reproduce the teacher encoder and can amplify speaker/word-length nuisance variation.

### Intra-unit temporal phases are the first real granularity improvement

The negative results above pointed to a structural problem: exact BPE pieces can span several phones, and single-token words have no internal token boundaries at all. A frame classifier forced to emit the same piece label across an entire word cannot represent within-token acoustic progression. The next experiment therefore split each teacher/flux acoustic segment into ordered deterministic temporal phases and expanded the lexicon in the same order.

Uniform phases improved monotonically up to about eight phases:

| target granularity | validation raw | validation top5 |
|---|---:|---:|
| tri pieces, no phases | 68.625% | 89.0% |
| tri pieces ×2 phases | 67.875% | 90.5% |
| tri pieces ×3 phases | 69.375% | 90.5% |
| tri pieces ×4 phases | 69.0% | 91.125% |
| tri pieces ×5 phases | 70.0% | 91.25% |
| tri pieces ×6 phases | 70.625% | 91.625% |
| tri pieces ×8 phases | **71.125%** | **91.75%** |
| tri pieces ×10 phases | 69.5% | 91.875% |
| tri pieces ×12 phases | 70.5% | 92.0% |

This is a small but real positive result: intra-unit temporal decomposition helps, while excessive uniform subdivision over-fragments short units. Context-independent piece×phase targets were worse (67.5% at 5 phases, 67.125% at 8), so cross-piece context still matters. Duration-adaptive phase counts — median teacher/flux unit duration divided by about 2.5 feature frames, capped at 12 — improved further to **71.5% validation / 91.75% top5** with 1,900 phase classes. This confirms the user requirement that token duration must not be equated with acoustic duration while also showing that measured acoustic duration structure is valuable.

The improvement is still not a final runtime rule: classes remain exact tri-context BPE-piece phases, often word-specific in the closed 100-word lexicon, and 1,900 output classes make the dense quadratic map expensive. It is best interpreted as evidence that the next correct step is compositional phone/subphone or latent-state decomposition, not larger independent word templates. Uniform position features alone did not help, so the gain comes from ordered acoustic state decomposition rather than trivially knowing absolute word position.

### Compositional MFA triphone phases reproduce the gain without word-piece templates

The next experiment replaced exact BPE pieces with the licensed Montreal Forced Aligner Russian pronunciation entries already preserved in `data/ru-mfa-pronunciation-msw100.json` (CC-BY-4.0). Phones were aligned inside each isolated word and split into ordered phases; decoding used the explicit pronunciation sequence for each of the same 100 words. This is compositional: the inventory consists of reusable phones/triphones rather than word-specific BPE fragments.

The first important negative is that context-independent phones are insufficient. With the same quadratic DSP→posterior bridge and DTW decoder, context-independent phones scored only about 55–56% validation, even with three phone-internal phases. Adding left or right context improved sharply; full triphone targets reached 67.375% without internal phases. Thus coarticulation/context is not optional detail — it is the dominant factor in this compositional representation.

Ordered phone-internal phases again provided the decisive granularity improvement:

| target inventory | validation raw | validation top5 |
|---|---:|---:|
| context-independent phones | 55.625% | 80.625% |
| left-context phones | 63.375% | 85.75% |
| right-context phones | 66.25% | 87.75% |
| word-position phones | 61.25% | 83.625% |
| triphones | 67.375% | 89.0% |
| triphones ×2 phases | 70.0% | 89.875% |
| triphones ×3 phases | **70.875%** | **90.5%** |
| triphones ×4 phases | 70.625% | 90.625% |

A strict segmental decoder with explicit duration priors improved context-independent phone decoding from 55.625% DTW to 58.125%, but remained far below context-dependent decoding. Mean-emission normalization was catastrophic (17.875–39.625%); raw summed negative log-posterior emissions were required. This confirms that duration information is useful but cannot replace accumulated acoustic evidence.

A second methodological bug was then found in the first hidden-refinement implementation: dynamic-programming backtracking wrote internal boundaries at the wrong index and then overwrote the final boundary, so degenerate segmentations fell back to the uniform initialization. Consequently the earlier “hidden-refined” experiment was actually an accidental uniform-segmentation control. After fixing backtracking, teacher-hidden k-means refinement genuinely moved about 12.7% of frame positions, but validation slightly decreased (triphone×3: 70.25% versus 70.875% uniform/proportional; corrected hidden-refined piece phases 71.0% versus 71.5% adaptive uniform). This is now a real negative result: unsupervised hidden-space refinement of phone boundaries does **not** improve the downstream explicit symbolic bridge, despite producing plausible local segments. It should not be cited as teacher benefit.

The strongest compositional result so far comes from using all 612,651 supervised frames rather than discarding most of them under a 220k cap. A class-balanced weighted covariance ridge over the full train set, still with explicit quadratic PCA64 features and uniform/proportional phone alignment, reached **71.5% validation / 91.5% top5** with 1,317 triphone×phase classes. This exactly matches the best exact-BPE adaptive-phase result while being compositional and much closer to the required phone/subword rule representation. It remains a research ceiling, not a final Pure Blood runtime rule: the frame posterior is still a dense statistical polynomial map and must be sparsified/audited or converted into explicit prototypes before it can satisfy the final no-ML-runtime requirement.

Adaptive triphone phase counts gave another small improvement. Median aligned duration divided by 2.5 frames and capped at five phases produced 71.25% validation under the original capped training regime; shorter two-phase/longer four-phase variants were 70.125–70.75%. Applying the all-frame class-balanced covariance ridge to this adaptive inventory produced the current best compositional validation result: **71.75% raw / 91.75% top5**. This slightly exceeds the best exact-BPE adaptive result (71.5%) while using reusable triphone/phone units rather than word-specific pieces.

Three segmentation alternatives were negative under controlled comparison:

| supervision segmentation | triphone×phase validation |
|---|---:|
| uniform/proportional pronunciation allocation | **70.875%** capped / **71.75%** all-frame adaptive |
| corrected teacher-hidden k-means refinement | 70.25% fixed3 |
| piece-anchored teacher/flux allocation | 68.125% fixed3 |
| explicit spectral-flux boundary adjustment | 68.875% fixed3 |

This does not prove teacher boundaries useless — the piece/flux segmentation still defines the supervised speech region and exact token order — but it does falsify the simple assumption that more acoustically adaptive phone boundaries automatically improve the downstream symbolic posterior. Proportional duration-weighted allocation is currently the best supervision control.

A legality gap remains but has narrowed materially. Fully explicit compositional acoustic templates built by averaging central cep-energy frames for the same triphone×phase inventory reached only 46.0% validation with ordinary squared DTW. Global variance weighting did not help materially (46.6–46.75%), while cosine-cost DTW reached 52.875% / 79.375% top5. Replacing fixed template concatenation with explicit diagonal-Gaussian mixture emissions improved this substantially:

| explicit non-neural acoustic model | validation raw | validation top5 |
|---|---:|---:|
| fixed triphone-phase templates, squared DTW | 46.0% | 69.25% |
| fixed triphone-phase templates, cosine DTW | 52.875% | 79.375% |
| central-frame Gaussian mix4, flexible DTW | 57.0% | 79.625% |
| ±1-frame context Gaussian mix4, flexible DTW | 60.875% | 84.0% |
| ±1-frame context Gaussian mix4, strict segmental DP | **65.5%** | **86.875%** |
| PCA48-context Gaussian mix4, flexible DTW | 37.5% | 60.25% |

The strict segmental result is important: forcing every input frame to be consumed exactly once in the ordered pronunciation×phase sequence is worth about 4.6 points over flexible DTW. Explicit duration priors are nearly flat around the optimum (65.0–65.5%), so most of the gain comes from preventing state skipping/compression rather than from duration tuning. Frame normalization was negative (50.875% flexible DTW), and PCA-compressed context was much worse than raw ±1 cep-energy context, so the gain is not merely “more context”: local explicit dynamics matter, while high-dimensional unsupervised context destroys the generative emission calibration.

This 65.5% is the first comparatively strong **non-neural, compositional, explicit acoustic-rule** result. It is still 6.25 points below the dense quadratic posterior ceiling (71.75%), but unlike that ceiling it consists only of deterministic DSP, reusable triphone-phase Gaussian means/variances/mixture weights, pronunciation sequences, and exact dynamic programming. Whether such classic Gaussian acoustic models satisfy the owner's “rules, not ML inference” requirement is still a legal/interpretability decision; they are far more auditable than the dense polynomial map, but they are still trainable statistical parameters and must not be misrepresented as hand-written phonetics.

Finally, validation-fusion numbers require a correction. The best full-validation linear fusion around 80.5% partly overfits the validation rows. Repeated random half/half validation cross-validation of the same weight grid selected an average 81.3% on the tuning half but only **78.75%** on the untouched half — barely above the 76.625% speech-DTW baseline. Therefore large fusion gains cannot currently be claimed as generalizing. The defensible conclusion is narrower: symbolic posteriors are complementary (oracle union with speech DTW is about 83–86%), but a robust calibration/decoding method that realizes that complementarity has not yet been found.

### Correct frontend alignment makes explicit Gaussian compositional rules competitive

A decisive implementation error was found after the first Gaussian experiments. The compositional artifact correctly declared its runtime frontend as `trim_rel=0.02` with six padding frames, but the offline Gaussian training/evaluation scripts were still using the older default `trim_rel=0.08` with three padding frames. As a result, teacher/flux segment end positions often extended beyond the shorter trimmed feature sequence; reusable cache construction silently clamped those positions and duplicated edge frames. In the 13,770-row train set this affected 133,044 nominal frame positions, about 21.7% of the supervised frame inventory. This was not a model property and should not be interpreted as a teacher boundary failure: it was a frontend-alignment bug in the research harness.

After correcting both training and validation to the declared frontend (`trim_rel=0.02`, `trim_pad=6`) and extracting central frames directly from the exact runtime DSP path, the same explicit diagonal-Gaussian triphone×phase model improved dramatically:

| explicit compositional Gaussian result | validation raw | validation top5 |
|---|---:|---:|
| wrong-trim/edge-clamped ±2 mix8, flexible DTW | 65.625% | 88.5% |
| wrong-trim/edge-clamped ±2 mix8, strict segmental | 67.25% | 90.125% |
| correct-trim ±1 mix4, flexible DTW | 69.5% | 90.75% |
| correct-trim ±2 mix8, flexible DTW | **73.5%** | **92.75%** |
| correct-trim ±2 mix8, strict segmental DP | **75.5%** | **93.5%** |

This is a major positive result. The explicit non-neural compositional model is now only about 1.1 points below the speech-only whole-word DTW validation baseline (76.625%) and above the previous dense quadratic posterior ceiling (71.75%). Unlike the dense posterior bridge, it consists only of deterministic cepstral/energy/ZCR DSP, reusable MFA triphone×phase Gaussian mixture parameters, finite pronunciation state sequences, and exact strict segmental dynamic programming. It is still a learned statistical acoustic model, not hand-written phonetic rules; legality under the owner's strict “rules, not ML inference” requirement remains conditional on accepting transparent classic Gaussian emissions as explicit rules. No neural weights, hidden vectors, ONNX, teacher runtime, or neural computation are present in the artifact or runtime.

The first Pure Blood implementation of this model is now real and measured. `rules_runtime.blood` decodes a compact quantized int16/base64 payload into explicit linear/quadratic Gaussian coefficients, builds the same ±2 cep-energy context vectors, computes all emissions without any neural operations, and performs strict ordered segmental DP for the 100-word pronunciation lexicon. `main.blood` adds `gaussian-recognize` and `gaussian-batch`. On the exact speaker-disjoint validation split, native Blood scored **75.125% raw** on 800 rows, close to the offline Python/Numba strict reference at 75.5%; differences are attributable to quantized parameters and small independent DSP/log arithmetic differences, not to a hidden model. Negative-control evidence is strong for simple nonspeech: all **100/100** silence/white/pink/brown-noise controls were rejected when distance rejection was combined with the explicit constant-spectrum/ZCR guard. Runtime measurements for validation were wall/user about **29.1/29.1 s** for 800 one-second rows (about **0.036 CPU seconds per audio second**, single-threaded batch process) and maximum RSS about **60.9 MiB**. The native binary is about **559 KiB** and the compressed rule artifact **4.456 MiB**. This is not yet a streaming incremental implementation; UV normalization and ±2 context are whole-utterance/non-causal in the current isolated-word proof. A single untouched heldout evaluation after validation freeze scored **75.25% raw / correct-all** on 800 exact speaker-disjoint rows (accepted 99.875%, wrong/all 24.625%), with wall/user about **30.7/30.5 s** and RSS about **60.8 MiB**; no heldout rows were used to tune the model or rejection threshold.

A fixed train-global cepstral normalization control was clearly negative under the corrected frontend: flexible validation accuracy fell to **60.75%** versus 73.5% for per-utterance UV normalization. Thus utterance-level variance normalization is not merely an implementation convenience; it carries substantial invariance needed by the compositional Gaussian model. This creates an explicit streaming research problem: reproduce the same normalization causally without destroying accuracy. Fixed-normalization failure must not be hidden when claiming streaming readiness.

The corrected result also changes interpretation of earlier negative controls. PCA/tieing/whitening experiments were run under the wrong-trim contaminated regime and are not definitive evidence about the corrected model. They remain useful negative diagnostics but must be rerun before strong conclusions are drawn. The immediate correct next steps are strict heldout measurement without further tuning, runtime-size/CPU optimization, causal streaming normalization, blank/silence/OOV competition for continuous speech, and only then scaling beyond 100 words.

### Correct-trim context sweep reaches 80.5% validation, but free EM and causal normalization remain negative

The corrected compositional Gaussian model was re-evaluated as a controlled context/mixture/segmentation sweep rather than scaled blindly. Strict ordered segmental decoding improved monotonically up to ±6 frames of local context and then regressed at ±8:

| correct-trim explicit Gaussian, mix8 unless noted | validation raw | validation top5 |
|---|---:|---:|
| ±1 context | 69.5% flexible | 90.75% |
| ±2 context, strict | 75.5% | 93.5% |
| ±3 context, strict | 76.625% | 94.125% |
| ±4 context, strict | 77.875% | 94.875% |
| ±5 context, strict | 78.375% | 94.875% |
| ±6 context, strict | **79.75%** | **95.0%** |
| ±8 context, flexible | 78.25% | 94.25% |
| ±4 mix4 / mix16 controls | 77.375% / 76.75% flexible | 93.625% / 93.375% |

Validation-only variance calibration further improved the ±6 strict model to **80.5% validation / 95.375% top5** at variance scale 0.75. A single untouched exact-speaker heldout evaluation after that validation freeze scored **78.375% / 94.75% top5** offline. This is a real improvement over the previous correct-trim heldout 75.25%, but still below the 85% gate; scaling beyond 100 words is not justified.

The exported quantized Pure Blood artifact `artifacts/rules-msw100-gaussian-ctx6mix8-var075-q16.json` (11.48 MiB, 1,372 classes, 8 diagonal Gaussian mixtures, 195 context dimensions, 100 labels, 1,773 finite pronunciation states) was run end-to-end by the native Blood runtime. Native validation was **80.375% raw** on 800 rows and untouched heldout **78.25% raw**, close to offline references; all **100/100** simple silence/noise negative controls were rejected. Validation batch wall/user time was 98.75/97.16 s for 800 one-second rows with 106 MiB RSS; heldout was 89.60/86.89 s. Thus the unoptimized ±6 runtime costs about 0.11–0.12 CPU s per audio second, worse than the ±2 proof and not yet sufficient against the teacher CPU target. This is explicitly a correctness/accuracy milestone, not a CPU or streaming claim.

Several important corrected negative results prevent false attribution:

- free Viterbi/EM re-alignment of pronunciation states collapsed to **39.875% validation** despite converging mechanically; uniform teacher/artifact-constrained segmentation is a useful structural prior, and unconstrained EM overfits/destroys it;
- teacher-hidden and spectral-flux phone-boundary variants were slightly worse than uniform correct-trim segmentation under strict decoding (**74.875%/74.75%** versus 75.5% at ±2);
- shared covariance whitening was strongly negative (best diagonal-shrunk alpha=0.5 only **72.25%** versus 77.875% baseline at ±4), so concatenated-context correlation is not the main bottleneck;
- full log-mel features collapsed (**48.75%**), while 20-coefficient cepstra were only marginally useful at ±2 strict (**76.625%**) and not better than the 13-coefficient frontend at ±4/±6;
- short-window transient/high-frequency features were negative (**75.375%** versus 77.875% at ±4);
- strict causal EMA normalization was much worse than UV (**69.625%** versus 75.5% at ±2), so causal streaming normalization remains unsolved;
- hard duration constraints were essentially flat (80.625% versus 80.5% best), and whole-word total-duration penalties were slightly negative on the stronger ±6 model;
- correct-trim dense quadratic symbolic posterior stayed at **70.75%**, below the Gaussian compositional model, and speech/Gaussian/posterior fusion plateaued at about **81% validation** despite an oracle union around 86.6%.

The immediate consequence is that brute-force context helps but is expensive and insufficient. The next implementation priority is a selective/beam/cascade decoder that preserves the 80% accuracy while scoring only a small union of candidate classes, plus explicit blank/silence competition for continuous OOV. In offline validation, restricting the ±6 strict Gaussian answer to the top-20 speech-DTW candidates preserved accuracy almost exactly (about 80.4%) while those 20 candidates use only about 287 unique emission classes on average instead of all 1,372; this motivates a real pruned implementation rather than further uncontrolled context growth.

### Time-synchronous lexical beam preserves accuracy and reduces native CPU 3.7x

The first selective decoder experiment is positive. A time-synchronous beam over the explicit finite pronunciation lexicon was prototyped offline and then implemented directly in `rules_runtime.blood`. Unlike the previous strict whole-utterance DP, the beam propagates only active pronunciation-state hypotheses frame by frame and caches emission costs only for classes reachable from active states. This is still exact explicit finite-state decoding in structure: every input frame is consumed, pronunciation states advance in order, and each state must consume at least one frame. Beam pruning is the only approximation.

Offline controls first exposed two implementation/search boundaries. A flattening bug made all words appear to start at state zero and produced meaningless scores; after fixing it, exact unpruned time-synchronous search reproduced strict segmental DP exactly. Global narrow beams prefer incomplete slow hypotheses because Gaussian emissions can be negative, so width-25/50 beams collapsed despite being technically active. Width 500 preserved the strict result exactly on validation; width 200 lost only about 0.375pp validation. Depth-aware remaining-state buckets also preserved accuracy at 20 hypotheses per bucket, but active-state measurements showed that ordinary width-200 already uses only about 167 unique emission classes per frame on average, versus all 1,372 classes in the brute-force decoder. Width 500 uses about 392 unique classes per frame. These are acoustic classes actually evaluated; total active state hypotheses are larger because several positions can share a tied class.

Native Pure Blood measurements with beam width 500 on the same quantized ±6 artifact are:

| native Blood decoder | validation raw | heldout raw | validation user CPU | heldout user CPU | RSS |
|---|---:|---:|---:|---:|---:|
| brute-force all-class strict DP | 80.375% | 78.25% | 97.16 s / 800 rows | 86.89 s / 800 rows | ~106 MiB |
| active-class lexical beam 500 | **80.375%** | **78.25%** | **25.91 s / 800 rows** | **25.71 s / 800 rows** | ~106 MiB |

Thus validation/heldout accuracy is unchanged within quantized-native precision while CPU falls about **3.7x** to roughly **0.032 CPU seconds per one-second input row** in single-threaded batch mode. All **100/100** simple silence/noise negative controls remain rejected, although the internal best-label field is still populated before rejection and therefore must not be interpreted as an accepted hypothesis. This is a real algorithmic runtime improvement, not quantization or a hidden neural shortcut. Remaining limitations are unchanged: UV normalization and ±6 context are non-causal whole-utterance operations in this isolated proof, the 85% accuracy gate is not met, continuous OOV is not solved, and width-500 pruning is still conservative. The next step is explicit filler/silence competition in the same finite-state beam, then smaller/depth-aware beams and reusable preallocated state rather than per-row lexicon reconstruction.

### Continuous finite-state decoding: blank-alignment root cause, compact filler calibration, and current negative boundary

The continuous-speech work then exposed a more important supervision bug than any decoder hyperparameter. The first forced-alignment interval builder discarded `<blk>` events and reconstructed piece boundaries only from non-blank events. This is incorrect for TDT forced alignment because blank emissions consume timeline frames. As a result, inter-word blank/pause frames were prepended to the next lexical piece. In row `ru-0003-1615`, the target word `что` was assigned DSP frames 262–310; after including `<blk>` events in the timeline, its teacher interval becomes 294–310. The finite-state decoder's event 288–300 was therefore not a short fragmented hallucination but a mostly correct acoustic detection. This validates the owner's warning that blank/silence and TDT duration semantics must be modeled explicitly rather than equating token/frame spans with acoustic word duration.

The same bug contaminated continuous acoustic training. Correcting piece segmentation to advance the timeline through **all** forced events while emitting segments only for non-blank pieces reduced the upstream adaptation frame inventory from 924,873 to 798,081 frames: **126,792 frames (13.71%)** were blank/pause contamination rather than lexical phone acoustics. The corrected extraction still covers all 1,341 adaptation rows with zero row errors, 20,250 triphone-phase classes, and the same licensed CC-BY-4.0 speaker-reserved upstream train supervision. A corrected `triphone-gaussian-blankaware22-16-adapttrain` model (3,620 mixture classes) and a 237-state phone/phase backoff model were trained offline; no teacher or neural operation is present in the resulting explicit Gaussian parameters.

Before this correction, continuous evaluation was also using mismatched model/frontend artifacts: robust q98-trimmed input was decoded with a Gaussian model trained on max-energy-trimmed hiddenflux frames and with a phone backoff trained under a different extraction regime. The controlled comparison showed the correct robusttrim22 pairing is better but still weak in oracle neighbor competition (about 45.2% target-win versus 40.8% for the mismatched hiddenflux22 artifact under the same robust frontend). This is why many earlier continuous numbers are evidence about harness errors, not final acoustic-model quality.

A first real continuous finite-state decoder now exists as a research prototype: a flat explicit lexicon FST over 1,808 licensed-Wikipedia vocabulary words, two explicit endpoint phases per phone, filler/background competition, word insertion penalty, optional phase-skip arcs, and exact sparse add-alpha bigram transitions. The sparse LM is derived only from aggregate Russian Wikipedia n-gram counts (`wikimedia/wikipedia`, `20231101.ru`, first 10 row groups / 10,000 articles; aggregate counts only, no article text redistributed). As an oracle upper bound using true word intervals/contexts, the Wikipedia LM improved morphological-neighbor target-win from 58.75% acoustic-only to **73.75% with causal left-only context** and **80.625% with non-causal left+right context**. This is strong evidence that explicit n-gram/FST context carries part of the teacher's linguistic knowledge. It is not a runtime accuracy claim.

The free-running decoder initially appeared to fragment words badly, but blank-aware truth correction changed the interpretation. On a small diagnostic set of four positive and four target-free validation rows, with the robusttrim22 acoustic model and over-flexible phone-backoff filler, positive filler calibration `fp=20` plus an explicit state-advance penalty `advpen=20` reached **4/6 position-aware target detections**. Phase-skip arcs increased recall from 3/6 to 4/6 but also increased false target events; the strict no-skip control had 3/6 recall and fewer false events. These are diagnostic numbers only, not validation gates. False accepts remain far above the <5% continuous-row requirement, and no scaling claim is made.

Controlled continuous decoder findings so far:

| controlled change | diagnostic effect |
|---|---|
| blank-aware truth correction | changed `что` 288–300 from false fragment to true detection; corrected reference 294–310 |
| positive filler penalty fp=20 | restored target competition against an over-negative independent phone filler |
| explicit state-advance penalty 20 | reduced short fragmentation and false targets, but can suppress all words if filler remains miscalibrated |
| phase-skip penalty 10 | recall +1/6 diagnostic target, at the cost of extra false events |
| center+delta context emissions | **negative**: 0/14 diagnostic target recall; not a useful continuous beam frontend |
| cross-word center+delta oracle | **negative**: about 20% target-win versus much stronger non-delta context |
| local end-margin rejection alone | **negative**: true and false target margins overlap; insufficient OOV rule |

Filler decomposition explains much of the failure. A low-energy filler alone is easy for correct speech to beat, but it does not model unknown speech. A full phone-backoff filler is the opposite: because it is an independent-frame mixture over thousands of phone/phase Gaussian components, it often scores correct target intervals 12–29 units/frame better than the correct target pronunciation chain. Even a compact 16/32-component non-target speech filler can fit target speech too well when it has no sequence, duration, or transition cost. Therefore filler cost cannot be treated as a calibrated probability merely because it is a GMM. The current positive `fp` penalty is an explicit validation-calibrated surrogate for missing sequence constraints, not a principled final OOV model. The required next step is a compact constrained unknown-phone/antiword path with explicit transition and duration penalties, not further unchecked filler mixture expansion.

The pinned `tinyasr.blood` Metal reference was also checked as a possible offline activation oracle. On three Russian validation rows, its encoder output had mean cosine only about **0.668** with the exact upstream activation trace, and a lag sweep did not explain the mismatch. It is therefore useful for source-level algorithmic ideas and portability experiments, but **not** an exact teacher activation oracle for rule extraction. This limitation must be preserved in provenance and no Metal/GPU performance claim is made on Linux.

Current continuous conclusion: blank-aware extraction is a real correctness fix, compact filler calibration makes the finite-state decoder start detecting true continuous targets, and explicit Wikipedia bigrams are validated as useful symbolic context. The remaining bottleneck is still acoustic/boundary discrimination plus a principled constrained unknown-speech model. Continuous OOV/coverage gates remain unmet.

### Constrained unknown-phone loop, occupancy duration, and boundary root cause

The next controlled experiment replaced part of the unconstrained filler behavior with a compositional unknown-speech path made from explicit pseudo-phone units. Each pseudo-unit is one MFA phone realized through the context-marginalized phone/phase Gaussian backoff; phones can chain through explicit finite-state edges. Corpus-frequency-weighted phonotactic bigram costs were built offline from licensed Russian Wikipedia aggregate unigram counts intersected with the open MFA pronunciation lexicon: 136,728 pronunciation entries contributed to a 70-phone initial/bigram cost artifact. This is explicit symbolic/lexical supervision, not a neural phone classifier.

This experiment immediately exposed the real boundary failure. Without an occupancy cost, a single pseudo-phone `<ph_ʂ>` covered the whole 27-frame decoded span of `что` (frames 287–313). The correct three-phone word was therefore not primarily losing because its exact acoustics were weak; the unknown path was allowed to stretch one phone state over several phones because Gaussian emissions are often negative and repetition was free. Adding a per-frame occupancy cost only to pseudo-phone units restored the correct detection even at a small penalty of 5: `что` again decoded as 287–313. This is strong validation of the owner's requirement for explicit transition/duration/rejection modeling. The present scalar occupancy cost is still a validation-calibrated geometric-duration surrogate, not the final phone-duration histogram model.

Diagnostic four-positive/four-target-free results remain far below gate, but the structure improved. With phonotactic unknown-phone loop `phonepen=20`, pseudo occupancy 5, filler penalty 20 and Wiki bigram scale 2, the blank-aware beam reached 2/6 position-aware target recall with 10 false target events, of which 6 occurred on target-free rows. Pseudo occupancy 10/20 gave the same 2/6 recall with 10/9 false events and 4 target-free events. These are controlled diagnostics only. Importantly, target-free false accepts no longer come mostly from silence/onset; the dominant positive-row errors are now morphological/boundary errors such as `этом` for `этому`, `тем` for `всем`, and `был` for `было`.

Exact-reference oracle rescoring shows that the acoustic rules often already prefer the correct morphological form when the boundary is correct:

| exact reference interval | blank-aware strict acoustic result |
|---|---|
| `этому` 123–151 vs `этом` | correct `-18.71` vs `-35.09` cost/frame |
| `всем` 247–263 vs `тем` | correct `-16.60` vs `-16.83`, only marginal |
| `было` 261–277 vs `был` | correct `-15.55` vs `-21.08` |
| `есть` 127–135 vs `если` | correct `-25.40` vs `-27.42` |
| `что` 294–310 vs `это` | correct `-25.09` vs `-2.27` |

Thus continuous failure is now mostly global segmentation/context/rejection, not simple absence of acoustic evidence. In `ру-0011-1516`, the beam fragments `этому месту` into short frequent forms/pseudo-phones because preceding unknown words are not represented as exact lexical context; correct Wiki bigrams such as `к этому` and `со всем` exist and are strong, but the decoder fails to establish the left context first. This motivates better unknown-word absorption and boundary-aware decoding rather than further threshold tuning.

Several controlled negative results narrow the search:

- applying a uniform per-frame occupancy penalty to **all lexical words** reduced false accepts only by destroying recall (2/6 at penalty 10–20, then 1/6 and 0/6 at stronger penalties); selective pseudo-phone occupancy is the useful version;
- moving from endpoint-2 to fuller endpoint-3 chains did not improve the beam under `advpen=20`, because each additional state transition adds another large hand penalty; transition cost and duration modeling must be derived jointly, not stacked arbitrarily;
- an end-of-word broad duration-range penalty (2–8 DSP frames/phone) did not solve morphological boundaries in the small diagnostic, although teacher-derived duration statistics show median about 6.67 DSP frames/phone with q10/q90 about 4/12;
- broadening exact-model variances by 1.5x improved some exact-reference neighbor margins but made the free beam over-reject (0/6 true and 0 diagnostic target-free false events in one control), so it is a tradeoff rather than a solution;
- high LM scale alone did not recover missing targets and increased some short frequent-word false accepts.

### High-energy blank splitting: correction of the blank-aware correction

Blank-aware extraction originally discarded every teacher blank frame. Energy analysis showed this was too aggressive: across validation blank spans, median normalized energy was about -0.24 and roughly half of blank frames were not low-energy silence. Teacher blanks include pauses but also coarticulatory transition/closure acoustics. The corrected `blanksplit22` extractor keeps low-energy blank gaps out of lexical phone training but deterministically splits high-energy blank gaps between adjacent pieces. It produced 919,939 supervised frames and 20,665 raw triphone-phase classes across all 1,341 adaptation rows with zero row errors, versus 798,081 frames in the strict blank-aware variant. A 4,033-class Gaussian and 240-state phone backoff were trained.

Exact-reference oracle results improved in the desired direction for several difficult endings: `было` versus `был` became much more strongly correct (`-15.00` versus `-6.56` cost/frame), and `этому`, `всем`, `есть`, and `что` remained correct or approximately tied-positive. However the free beam did not yet improve end-to-end: diagnostic recall remained 2/6 and target-free false accepts stayed high. This is evidence that training-boundary correctness is necessary but not sufficient while the decoder's unknown/context/duration model remains weak.

A further supervision invariant is now explicit in the traces: TDT events carry `duration` values including zero. About 1% of nonblank events have duration zero in a 200-file sample. The current interval reconstruction uses frame differences and therefore handles most nonzero durations correctly, but it still gives zero-duration emissions a small nonzero span through the `frame+1` boundary convention. This must be corrected and, more importantly, token emission time must continue to be treated as a constraint/alignment signal rather than literal acoustic duration. This is exactly the owner's earlier warning and remains an active extraction-correctness item.


### Type-aware emission collision fix and explicit context oracle

A further implementation root cause was found in the continuous beam research prototype. Exact triphone Gaussian classes and marginalized phone-backoff Gaussian classes both use zero-based numeric indices into different inventories. The first compressed-emission implementation deduplicated states by numeric class alone, so exact class `N`, lexical-backoff class `N`, and pseudo-phone backoff class `N` could incorrectly share one emission. In the 100-target plus pseudo-phone control lexicon this affected **94 colliding numeric classes and 389/1,271 states**. The corrected implementation deduplicates by explicit `(type,class)` identity and distinguishes intentional pseudo-phone backoff (`typ=2`) from missing-context lexical backoff (`typ=1`). This is a correctness fix independent of whether end-to-end accuracy immediately improves.

The first fixed full 88-row validation control did **not** solve continuous decoding: target-only fixed beam coverage was **29/161 target references (18.0%)**, with 317 false target events and 35 false events on the 10 target-free rows, versus 31/161 (19.3%), 324, and 41 for the previous colliding implementation. Thus the collision fix is necessary but insufficient; it slightly reduces false output while losing a few marginal correct events. It must not be represented as a performance breakthrough.

A separate oracle experiment measured whether explicit finite-state language context carries information beyond local acoustics. For 120 teacher-forced target intervals, filler-normalized local scans competed each correct target against corrected broad neighbor-first anti-candidates. Using true adjacent words only as an upper-bound context signal, explicit Wikipedia bigram costs improved target-win rate as follows:

| oracle boundary/context scan, 120 refs | target-win |
|---|---:|
| acoustic scan only | **61/120 = 50.8%** |
| causal left context, beta=50 | **78/120 = 65.0%** |
| left+right context, beta=50 | **89/120 = 74.2%** |
| left+right context, beta=80 | **90/120 = 75.0%** |

This is not runtime evidence because boundaries and adjacent words are oracle-supplied. It is nevertheless strong proof that explicit n-gram/FST context can correct exactly the observed morphological errors: examples rescued at beta=50 include `к этому` over `этом`, `то есть` over `является`, and `было` over `был`; `со всем` remains a genuine near-homophone boundary ambiguity because `со+всем` differs from `совсем` mainly in one reduced vowel and requires lexical/contextual evidence rather than local acoustics.

After the type-aware collision fix, the compact target+context beam became meaningfully cleaner on the first eight positive validation rows: the same **4/14 target coverage** as the target-only control but only **10 false target events instead of 29**. On the first eight target-free rows, four rows had zero target events; the other four still produced seven target false accepts (`этом`, `стран`, `его`, `были`, `хотел`, `что`, `как`). This is progress in explicit competition but remains far above the <5% row-level OOV gate and does not yet establish high recall. Controlled pseudo-backoff penalties were negative: `PBEP` 5/10/20 did not improve coverage and increased false lexical accepts because making unknown speech expensive forces the decoder to hallucinate lexical words. Per-frame pseudo occupancy penalties were likewise not a solution once explicit Gaussian duration costs were present. The next structural requirement is therefore a word-like unknown-speech path with one entry cost per contiguous phone region plus transition/duration constraints, not merely a larger per-phone penalty.

A quantitative duration-truth check reinforces the earlier TDT warning: in the current blank-aware teacher target intervals, **123/161 validation target references (76.4%) have length exactly 17 DSP frames**, and most of the rest cluster at 33/9/13 frames. This is quantization from encoder-frame TDT token spans (typically 4 encoder frames ×4 DSP frames plus the inclusive endpoint), not believable acoustic word duration. Consequently these intervals are useful for approximate position/overlap evaluation but must not be treated as reliable phone/word duration truth. Duration statistics or boundary claims derived directly from them remain suspect; explicit acoustic segmentation/forced phone alignment is still required.

### Acoustic phone occupancy durations, lattice duration verification, and false-segmentation evidence

The duration-truth problem was then attacked directly instead of using TDT token spans. `extract_acoustic_phone_durations_r2.py` reruns the offline explicit finite-state Gaussian Viterbi aligner inside teacher BPE intervals on all reserved-speaker-excluded upstream train rows and backtraces the occupancy of each canonical phone. The resulting artifact covers **1,341/1,341 rows with zero row errors and 54 phones**. These durations are still constrained by teacher piece intervals and are not perfect truth, but they are real acoustic Viterbi occupancies rather than quantized token spans. Median q10/q50/q90 values are typically about 2/5–8/13–16 DSP frames; distributions remain broad and speaker/rate dependent, so they are useful as penalties/features rather than hard truth.

A controlled negative must be preserved: the round-2 acoustically realigned Gaussian inventory did **not** improve exact target/neighbor oracle competition. Under the same scan harness it reached only about **32.5% target-win**, below the roughly **49.4%** best expanded shift/pad control. This means acoustic realignment alone did not solve the continuous acoustic model, despite producing useful occupancy diagnostics.

The positive result is the first quantitatively validated explicit duration rule in the lattice verifier. `scanword_duration_lib.py` backtraces per-phone occupancy from the exact ordered scan path; `eval_lattice_duration_verifier.py` combines filler-normalized scan score with normalized occupancy error. On 395 lattice candidates from the controlled 16-row validation subset:

| candidate-instance rule | strict TP | strict FP | strict FN | strict TN |
|---|---:|---:|---:|---:|
| scan score >=100, no duration | 7 | 22 | 0 | 366 |
| score - 20×duration-z >=100 | 7 | 15 | 0 | 373 |
| score - 50×duration-z >=100 | 6 | 6 | 1 | 382 |
| score - 100×duration-z >=50 | 7 | 11 | 0 | 377 |

After overlap non-maximum suppression, the lambda=50/threshold=100 verifier accepts **5 true and 4 false candidate instances** on these 16 rows, instead of 6 true and 12 false without duration at the same rough operating point. This is still a small development subset and not a gate result, but the error analysis is concrete: false `они` in `побережья` has occupancy `[2,18,2]` for `[ɐ,ɲ,i]`, exactly the predicted one-phone stretching failure, while true controls such as `что`, `этом`, `было`, and `всем` have much lower normalized occupancy error. Important remaining false instances are `время` inside `уважением`, `больше` overlapping `буш`, morphological neighbors `это/эта/этот`, and `все` inside the reduced `рек к` region.

Two related negative results constrain the next design. First, simple DSP boundary observables are weak: on 80 teacher-aligned upstream rows, energy/flux/slope features at word starts/ends versus word-internal frames reached only about **AUC 0.51–0.55**. A logistic boundary diagnostic likewise had AUC about **0.522**. Therefore a trivial flux/energy boundary veto is not sufficient. Second, explicit left-context finite-state filler increments are often negative on real speech; they are useful as a competitive background but cannot yet provide calibrated absolute accept/reject thresholds.

Wide competitor scans show why broad multiword competition remains necessary. Exact+one-sided acoustics strongly prefer correct `уважением` over false `время` (**424.75 vs 125.80**) and correct `восточно` over false `была` (**164.25 vs 131.41**) in fair windows. In contrast, correct `побережья` and `приветствовал` remain strongly negative under the current continuous Gaussian model, and false `больше` remains very high (**504.08**). A controlled missing-pronunciation test adding explicit rule-based `буш`/`буша` entries showed partial evidence for the coverage hypothesis: `буша` became positive (**220.13**, aligned 405–440), although it still did not beat false `больше`. Thus antiword coverage, pronunciation rules, duration occupancy, and LM context are complementary; none is sufficient alone.

Finally, a configuration-contamination lesson is now explicit: lattice generation and lattice verification must use the same `TRIMREL`/trim frontend. A full-88 lattice run initially used the default robust trim while the verifier used near-no-trim features, shifting references by roughly 37 frames and invalidating comparison. That run was discarded and restarted with matched `TRIMREL=1e-9`; only matched-frontend lattice evidence is admissible.

### Calibrated overlapping-context acoustic scale, full88 verifier baseline, and compositional antiword evidence

A further calibration root cause was isolated in the lattice verifier. The acoustic feature at each DSP frame is a concatenated 13-frame context window. Adjacent observations therefore share most underlying cepstral frames, so treating every emitted context window as statistically independent inflates acoustic evidence by roughly an order of magnitude. The continuous beam already used an acoustic scale near 0.1 in several controlled local experiments, but the scan verifier had accidentally used raw scale 1.0 while keeping explicit phone-transition penalties fixed. Controlled scans at scale 0.05–0.1 are therefore not arbitrary score tuning: they correct a dependence/calibration mismatch between Gaussian emissions and explicit finite-state transition costs.

Hard wide-window competitor scans at calibrated scale 0.05 reverse exactly the previously unexplained broad-competitor failures:

| fixed wide-window competition, scale 0.05 | result |
|---|---|
| `восточно` vs false fragment `была` | **78.75 vs 25.45**, correct wins |
| `побережья` vs false fragment `они` | **56.92 vs 39.25**, correct wins |
| `приветствовал` vs false fragment `больше` | **57.86 vs 47.75**, correct wins |
| `уважением` vs false fragment `время` | **69.55 vs 32.12**, correct wins |

At scale 0.1 the same direction holds for `восточно`, `побережья`, and `уважением`; `приветствовал` is positive but still slightly below `больше` (56.40 vs 90.46). Explicit rule-generated `буша` becomes positive but does not beat `больше` at 0.1; at 0.05 the correct full word already wins before G2P. This is strong evidence that broad compositional competition can reject fragments, provided the correct word or multiword path is actually represented in the decoder.

A full88 matched-frontend lattice run was completed with `TRIMREL=1e-9`. An operational bug in the output naming (row id only, no selection index) was corrected by recovering indices from per-row logs; no acoustic rows were rerun for that fix. The calibrated scale-0.05 verifier over all 88 validation rows produced 3,870 scan candidates, including 77 strict-positive candidate instances. Without broad antiword competition it still fails OOV badly. After overlap NMS, examples are:

| scale-0.05 verifier, no broad competition | strict TP | strict FP | target-free rows with FA |
|---|---:|---:|---:|
| no duration penalty, score >=15 | 42 | 718 | 10/10 |
| duration lambda20, score >=15 | 18 | 145 | 10/10 |
| duration lambda20, score >=30 | 5 | 17 | 2/10 |
| duration lambda50, score >=30 | 2 | 3 | 0/10, but only 5 positive rows hit |

Thus the calibration fix is necessary but not sufficient: thresholding can reject target-free rows only by destroying command coverage. This confirms that rejection must come from explicit competing lexical/phone paths rather than a scalar threshold.

Explicit LM context was then tested as a post hoc lattice-candidate feature. It is useful for morphology but harmful as a global additive acceptance bonus. In overlapping candidate groups containing a strict true candidate, acoustic score alone chose the true form in **41/60** groups; adding sparse-Wikipedia context reward chose it in **45/60**. Concrete corrections include false `чтобы` → true `что` and false `эта` → true `это`. However adding the same LM reward globally increased accepted false candidates because almost any speech region can find some plausible context in a broad lattice. Therefore LM context should arbitrate overlapping lexical competitors inside a finite-state decoder, not independently raise acceptance thresholds.

The deterministic orthographic Russian G2P baseline was improved and measured against the open MFA pronunciations of the 100-command lexicon. It is deliberately explicit and small: letter-to-phone rules, palatalization, final/adjacent devoicing, affricates, exceptional `его/-ого/-его/сегодня/чт-`, and a few vowel-reduction variants because stress is unknown. Current controlled coverage is **42/100 exactly matching** the MFA reference and mean phone-edit distance **0.162 per reference phone** when the best variant is used. This is not yet a runtime component, but it validates a transparent pronunciation-coverage mechanism for proper nouns/OOV items absent from MFA. Upstream FLEURS train analysis shows 1,045 missing orthographic types and 1,793 missing tokens out of 28,600 (about 6.3% tokens), so pronunciation coverage is a real requirement rather than a corner case.

The decisive target-free diagnostic is now compositional. For each of the 10 target-free validation rows, the highest-scoring false verifier candidate was compared in a wide fixed window with the correct transcript word(s) known only for oracle analysis. At scale 0.05, correct broad words or concatenated multiword phone sequences usually dominate the false fragment. Examples:

| row | false fragment | correct competing path evidence |
|---|---|---|
| ru-0093-1536 | `того` 25.13 | `о необходимости` sequence **62.72**, `необходимости` 56.34 |
| ru-0096-1531 | `этого` 56.16 | correct `восточного` **83.16** |
| ru-0099-1598 | `который` 31.57 | correct `врезался` **50.16** |
| ru-0112-1598 | `том` 36.66 | `внутри здания` sequence **87.39** |
| ru-0204-1531 | `этого` 25.07 | correct `восточного` **59.53** |
| ru-0237-1598 | `который` 39.22 | `три человека` sequence **55.46**, `человека` 52.87 |
| ru-0256-1531 | `этого` 26.90 | `африканские острова` sequence **77.43** |
| ru-0287-1650 | `было` 27.65 | `активную жизнь` sequence **38.16** |
| ru-0303-1527 | `решения` 47.75 | `с нарушением` sequence **59.91**, `нарушением` 49.01 |
| ru-0305-1536 | `нас` 40.29 | correct `помещениях` **120.55**, `оставаться` 49.96 |

These are oracle diagnostics, not runtime accuracy: transcript identities were used only to test whether the explicit acoustic model contains enough evidence. They do not count as validation performance. The conclusion is nevertheless important: the main missing component is a scalable compositional lexicon/multiword decoder and candidate generator, not necessarily a better isolated-word acoustic score.

A prefix-tree compatibility test gives a positive implementation signal. Left-context-only lexical acoustics (`L|left|phone`, backed off to marginalized phone classes when necessary) preserve the correct winner in all four hard wide-window scans:

| hard case, scale 0.05 | exact+one-sided margin direction | left-context-only result |
|---|---|---|
| `восточно` vs `была` | correct | **58.81 vs 13.33** |
| `побережья` vs `они` | correct | **72.02 vs 23.85** |
| `приветствовал` vs `больше` | correct | **54.44 vs 42.24** |
| `уважением` vs `время` | correct | **37.21 vs 29.23** |

Left-context units are compatible with a pronunciation-prefix trie because their identity depends only on the prefix already decoded, unlike exact triphones that require future right context. A full 20,308-word flat lexicon control has 325,976 states, takes about 21 seconds and 1.75 GiB RSS for one row in the unoptimized Python/numba research decoder, and writes about 55 MiB of dense `endnow` lattice per row. The first prefix-trie construction for the same vocabulary has **104,842 acoustic states in 52,541 nodes** and only **1,513 compressed emission rows** for the test row, about a 3.1x state reduction before further sharing/pruning. This is the immediate implementation path: broad prefix-trie/WFST candidate generation, calibrated scale, explicit duration/transition costs, LM arbitration among overlapping competitors, and target command verification.

### Corrected Wiki normalization, morphological competition, and short-function-word evidence

A major implementation error was found in the Wikipedia language-model extraction used by the continuous decoder research. The original normalizer applied NFKD and removed combining acute accents but never recomposed NFC. Russian `й` therefore decomposed into `и` + combining breve and was then split or corrupted by the `[а-яё]+` tokenizer: examples include `который` becoming a false `которыи`-like form and `сейчас` splitting around the combining mark. This affected unigram, bigram, and trigram counts and helps explain why the first explicit LM arbitration underperformed its oracle upper bound.

The corrected extractor uses NFKD, removes the stress mark, recomposes NFC, and then casefolds/tokenizes. Rebuilt licensed-Wikipedia artifacts from the same 10k-article research cache are `/tmp/ruwiki-ngrams-10g-fixed.pkl` (591,998 unigram types, 6,160,479 bigram types, 10,105,442 trigram types, 14,905,396 tokens) and `/tmp/ruwiki-sparse-lm-fixed-top20000-alpha3.npz` (20,192 vocabulary entries and 2,252,791 sparse edges). The old sparse LM is retained only as a corrupted-control artifact and must not be used for new beam generation.

Corrected-LM oracle evidence is positive but remains an upper bound, not runtime recognition: on the controlled validation oracle set the corrected causal-left context improved target-win rate from about **58.75% acoustic-only** to **76.875%**, and non-causal left+right context to **82.5%**. These numbers use true neighboring words/intervals and therefore measure the information available to a decoder, not achieved decoding accuracy.

Two concrete row-1 (`ru-0006-1587`) corrections show why this matters:

1. The missing morphological form `сообщено` is absent from MFA entries. Localized morphological-family scan augmentation with explicit G2P added `сообщено` at frames 340–397 with filler-normalized score **93.7**, almost tied with false/neighboring `сообщил` at **94.2**; `сообщены`/`сообщена` were also close. Corrected raw LM costs strongly favor the true sequence: `было→сообщено` cost **7.34** versus `было→сообщил` cost **19.48**, and `сообщено→в` cost **1.95** versus `сообщил→в` cost **2.98**.
2. Pseudo-phone-supported short-word scanning added the correct function word `в` at frames 222–240 with positive acoustic gain **+5.96**. With exact first-order lattice DP, no duration penalty in candidate dedup (`dl=0`), overlap penalty 0.5, and the corrected LM, the decoder selected the linguistically correct chain **`заболевания в этом`**. With `dl=2`, the duration-z penalty preferred a longer boundary of `заболевания`, destroyed the chain, and selected wrong morphological competitors. Thus duration penalties are useful for rejecting stretched pseudo-phone fragments but are not yet safe as boundary-selection costs.

This is a real but narrow positive result. The same row still over-segments later speech into frequent fragments such as `все/же/более`, and full-subset joint decoding remains poor. Controlled 24-row subset joint metrics (16 positive rows plus target-free rows 78–85) under corrected LM and short/morph augmentation were still approximately **6–9 true target hits versus 136–213 false target instances**, with almost every negative row producing at least one false target-like event depending on insertion/LM settings. These are not acceptance gates; they demonstrate that global chain decoding is still the bottleneck.

A benchmark-labeling root cause was also isolated. Rows called “target-free” are target-free only for the original 100-command set, not for common Russian words that happen to be in that set. Licensed transcripts in negative rows genuinely contain casefolded tokens such as `это`, `что`, `было`, `как`, `они`, `этом`, and `мне`. Examples: row 79 begins `Это` and contains `было/мне`; row 80 contains `Они/было/как`; row 83 begins `В этом`; row 84 contains `что/было`. Counting those true lexical occurrences as hallucinated command false accepts is invalid. Evaluation now excludes casefold exact transcript tokens when measuring negative-row false accepts, while morphological variants not present in the transcript remain false. Even after this correction, false accepts remain high; the label fix is necessary but does not solve decoding.

### Blank/transition filler and trigram negative evidence

Teacher blanks are not uniform silence. The first blank-transition filler experiment trained a 16/32-component explicit Gaussian-mixture artifact from teacher blank timeline spans. A corrected v2 artifact (`train_fleurs_interword_blank_filler.py`) includes only blanks whose next nonblank BPE piece starts a new orthographic word, excluding TDT blanks between pieces inside a word. It uses 138,428 context-window frames from 1,341 upstream train rows. This is offline teacher-guided supervision only; the resulting runtime rule representation is explicit waveform/DSP mixture scoring.

Controlled row-1 scans combining low-energy filler with this inter-word blank filler show a large rejection effect but not yet better identity competition:

|| low filler | low+interword-blank filler |
|---|---:|---:|
| correct `этом` | 31.72 | 24.48 |
| false `этому` | 27.26 | 22.12 |
| correct `сезоне` | 28.83 | 2.47 |
| false `более` | 41.54 | 15.77 |
| false short `у` | 21.76 | 11.33 |
| false short `же` | 19.35 | 6.93 |
| correct `было` | 30.59 | 24.22 |

Thus blank-transition competition sharply reduces fragment acceptance scores, but it also reduces correct long-word gains; false `более` still dominates correct reduced `сезоне` acoustically. It is promising as a rejection/OOV background, not as a standalone solution to morphological identity.

A beam-pruned second-order trigram lattice decoder was implemented with corrected raw n-gram backoff. The row-1 result is currently a controlled negative/insufficient result: even at beam width 100 it preferred direct false `этому` over the correct `заболевания в этом` chain, whereas exact first-order decoding with the same lattice selected the correct chain. Sparse trigram backoff changes almost every transition cost because most exact triples are unseen, and beam pruning interacts with oversegmented positive fragments. Exact second-order decoding or a better backoff/interpolation implementation is required before claiming trigram value. The earlier oracle trigram signal therefore still does not transfer to runtime decoding.

### Corrected-LM beam regeneration evidence

A row-1 controlled recall-beam regeneration using the corrected sparse LM already shows a large candidate-generation difference. At the teacher reference end for `этом`, corrected-LM beam rank improved from approximately **10,338** in the corrupted-LM beam to **0** in the corrected-LM beam; `было` changed from rank **1** to **12**. This is candidate recall/rank evidence, not recognition accuracy, but it confirms that the normalization bug materially damaged the beam search itself rather than only post hoc arbitration. Full 24-row corrected-LM beam regeneration and rescanning are therefore required before final comparison; current poor joint-decoding metrics still use lattices seeded mostly by corrupted-LM beams.

### Corrected continuous split, bounded-gap segmental DP, and why LM cannot be the primary OOV mechanism

Two benchmark-mapping defects were corrected before the next decoding comparison. First, `/tmp/durscan100-N.pkl` and beam artifact suffixes are **selection positions** in the compact positive/negative selection list, not validation row indices. Second, the earlier rows 78–85 are not target-free under corrected full-word references. The corrected validation split has 69 positive rows with 145 target tokens, 10 genuinely target-free rows (`[28,29,30,34,52,55,60,69,77,78]`), and 9 excluded mismatched rows. Any earlier negative-FA statement based on rows 78–85 is invalid.

After correcting this mapping, duration-constrained independent scanning has a measurable oracle upper bound: **97/145** correct target ends within ±16 DSP frames and **57/145** strict intervals. The mapped direct-beam baseline is much lower (**21/145** end±16) but produces false target events in 5/10 genuine zero-target rows. Thus scan acoustics contain substantial target evidence, while independent scan thresholds are not a decoder: threshold 0 gives 88/145 end±16 but about 27k false candidate instances; threshold 10 drops to 27/145 with about 1.2k false instances.

Oracle antiword competition was then tested under three increasingly controlled conditions. Exact free-scan antiwords alone beat target hallucinations in only **3/13** hard cases. Fixed-boundary exact controls win **8/13**, and one-sided free-scan backoff improves free competition to **6/13** with mean target-minus-antiword delta near zero. This isolates boundary search and joint segmentation as the dominant bottleneck, not merely absence of a broad anti-lexicon.

The first oracle-vocabulary segmental DP contained a structural error invisible in single-word scans: it required the previous word to end exactly at `start-1`. Real continuous chains have short blank/coarticulatory gaps; for example row 9 has correct scan arcs `сводки` 520–555 followed by `подтверждают` 562–656. The correct chain was therefore formally impossible even when every correct arc was present. A bounded-exact-end segmental DP (`continuous_segmental_dp_lib.py`) now allows gaps up to 15 frames with explicit gap cost while still forbidding overlap.

Controlled oracle-vocabulary results after this repair are diagnostic rather than runtime claims:

* Row 30 (zero target): with no LM, target insertion penalty 8, and word insertion penalty 2, the decoded path contains **no target-command outputs** and instead includes substantial correct background structure: `хотя внутри здания ... когда три ... пострадал человека находились ... не пострадал`. Lower target penalties still hallucinate `поддержку`, `является`, `что`, `только`, and other frequent words. This is the first oracle-vocabulary zero-row configuration in which rejection arises from a coherent compositional background path rather than a scalar threshold.
* Row 9: correct broad content words (`некоторым/сообщениям/количество/достигает/официальные/сводки/ранены/цифры/неизвестны`) appear in several no-LM configurations, and correct `еще` is recovered around 976–1002 versus reference 990–1022 in some configurations. Correct `были` is often recovered with overextended boundaries; correct `что` appears only in some target-penalty configurations and is still unstable. False `только` spanning approximately 663–706 remains a hard hallucination because the true region contains the numeric token `30`, which is not yet represented as spoken Russian numerals in the lexicon.
* Row 7: correct broad arcs are strong (`это` approximately 544–568 score 8.94; `заявление` approximately 580–651 score 15.08), but false morphological neighbor `этот` overextends to approximately 544–589 with score 12.83. Correct `это` is still not reliably selected. The true sequence has a 32-frame gap between `приветствовал` and `это`, larger than the current bounded gap, and `это→заявление` is locally contiguous. This is now a concrete morphology/boundary competition failure rather than absence of acoustic evidence.

The corrected-LM experiment also produced an important negative result. The true row-9 factual sequence has very high Wiki transition cost: the transition sum is about **249.39** before scaling, versus correct-chain acoustic scan reward only about **104.84**. Costs are dominated by rare but valid transitions and missing items (`сводки`, numeric `30`, `официальные→сводки`, `цифры→еще`, `еще→неизвестны`). Even LM scale 0.25 nearly erases the correct chain, while common short hallucinated target sequences (`это/время/его/может/есть`) are inherently fluent. Therefore a generic Wiki LM must not be the primary OOV acceptance mechanism. It can arbitrate close morphological competitors only after acoustic/boundary competition is correct; using it as a global additive objective actively favors frequent short-command hallucinations.

Independent-scan boundary pathology is now concrete. In row 9 both correct `что` and correct following `до` have their best independent arcs starting around 642 and ending around 669–672, almost completely overlapping, whereas references are contiguous (`что` 650–666, `до` 666–682). Non-overlapping joint decoding cannot use those independently overextended arcs. This validates the user's boundary/context constraint: the next decoder must perform boundary-aware joint allocation of edge frames (or direct finite-state lexical beam), not merely concatenate independent fixed-start scan winners.

The immediate validated direction is therefore: shared-prefix finite-state broad lexicon beam with explicit filler gaps, target-asymmetric insertion priors, word/segment duration modeling that does not destroy long correct words, numeral normalization, and pairwise/joint boundary refinement. Scaling anti-vocabulary before those mechanisms would only increase hallucinated competition.

### Context-variant trie, local arc evidence, and overextended false-word pathology

The next controlled experiment replaced the first left-context-only prefix trie with a proper context-variant pronunciation trie (`trie_beam_fast_lib.py:build_trie_context_lexicon`). Each trie node is copied for the possible right contexts of its center phone. Continuation copies can advance only through the parent variant whose right context is the child phone, so future lexical branches are represented as parallel hypotheses without consuming future audio. Boundary backoff follows the validated scan representation: initial phones use known right context rather than pause-edge `<w>` units; final phones use known left context because cross-word right context is unknown; internal phones prefer exact triphones and then one-sided continuous-context backoff. For the corrected top-20k Wiki vocabulary the row-0 research lexicon has **141,349 acoustic states in 51,386 nodes**, but only **4,989 unique compressed emission rows** for the row; Python/numba decode is about 2.6–5.4 s/row. These are research measurements, not Pure Blood runtime claims.

Two implementation defects in the first trie beam were isolated and repaired. First, `L|<w>|phone` word-initial classes encode utterance/pause edges and are systematically wrong inside running speech. Second, cumulative terminal cost is not a useful local word score: correct words can be acoustically present but receive poor cumulative rank because earlier segmentation was wrong. The decoder now exposes `localnow` and `startnow` in addition to cumulative `endnow`. `localnow` is the acoustic path cost since the explicit word start, so filler-normalized arc margin can be computed as `sum(filler[start:end]) - localnow[end]`. This converts the trie into a boundary-aware lexical arc generator rather than a one-pass transcript heuristic.

Controlled row-0 (`ru-0003-1615`) evidence shows that correct compositional arcs do exist even when the global transcript is wrong. With context-variant units, hard duration bounds, and occupancy 0.1:

| correct word | approximate best local evidence near reference |
|---|---|
| `солнечная` | rank **1**, margin **8.59**, arc 348–399 |
| `вращается` | rank **22**, margin **8.00**, arc 449–498 |
| `система` | rank **84**, margin **3.01**, arc 403–439 |
| `сказал` | rank **95**, margin about **−0.60**, arc 286–306 |
| `тысячи` | rank **148**, margin **1.45**, arc 50–74 |
| `что` | rank **176**, margin **3.86**, arc 326–339 |

`аристарх` is absent from the top-20k vocabulary but present in the top-50k LM vocabulary and MFA/G2P entries; this is a lexicon-coverage gap, not an acoustic failure. `солнца` and `назад` sometimes have no valid hard-duration arc because terminal-state self-loops still merge into overextended paths before terminal duration can be applied. This confirms the earlier theoretical warning: a terminal duration penalty cannot fully repair paths after Viterbi has already discarded alternative starts.

The same local-arc lattice exposes the exact false-positive mechanism. Wrong broad words are not merely fluent; they receive larger explicit acoustic margins by stretching across several correct words or into trailing low-energy frames:

| false arc | margin | length | correct structure underneath |
|---|---:|---:|---|
| `вычислить` 367–420 | **14.92** | 54 | overlaps correct `солнечная`/`система` region |
| `мандат` 525–589 | **17.21** | 65 | overlaps correct `вокруг/солнца` region |
| `прибытии` 596–691 | **39.22** | 96 | tail of `солнца` plus trailing low-energy frames |
| `мили` 50–93 | about **14.9** in loose scan | 44 | reduced interior of `тысячи/лет` region |

Segmental DP over these local arcs reproduces the failure cleanly: without LM it selects `мили/зло/аннексии/вычислить/насчитывается/лондон/прибытии`; adding oracle correct arcs does not change the winner because false arcs have larger acoustic margins. Sparse Wiki bigram LM in the segmental DP is again a controlled negative as a global objective: at moderate/high scale it creates fluent but wrong chains such as `площади москвы прибыла`. This confirms the previous conclusion with local arcs rather than scan artifacts: LM may arbitrate close correct competitors later, but cannot be the primary OOV/acceptance mechanism.

Several controlled negative results narrow the search:

1. **Positive advancement penalty** (`advpen` 0.5–2) suppresses long false words but destroys correct long-word arcs even faster; it is not a usable duration model.
2. **Tight hard duration gates** reduce trailing-silence overextension (`прибытии` margin falls 39.2→26.2 and end 691→661), but correct `система` loses its valid 403–439 arc because teacher-derived word durations include blank/coarticulatory padding and are longer than the acoustic word core. Simple hard word-duration gates are therefore unsafe.
3. **Variance floor/sharpening ablations** do not reverse the main false winners. Raw variance slightly improves correct `что` over `мили`, but false `мандата` still beats correct `солнца` on the correct reference interval.
4. **Proper mixture logsumexp instead of max-component scoring** changes costs by only hundredths in these hard cases and does not alter rankings. The max-component approximation is therefore not the main cause of hallucinations.
5. **Occupancy penalty** is necessary but insufficient: 0.05–0.1 removes some free-duration pathology, while 0.5–1.0 collapses almost all lexical coverage.

Frame-level inspection gives a precise boundary cause for early words. Around reference `тысячи` 27–75, frames 27–38 are very low energy and are explained better by filler than by the correct initial `R|t̪|ɨ` unit; the correct initial unit becomes competitive only near frames 39–40. Thus teacher reference starts include leading closure/transition material that should often be filler, while false interior words such as `мили` exploit free filler skipping and start at frame 50. This is not solved by scalar thresholds: the joint decoder needs explicit allocation of edge frames among filler, previous word, and next word, plus duration states that preserve alternate starts instead of terminal-only filtering.

The immediate next implementation requirement is therefore a multi-start/beam duration-aware lexical decoder: retain several start-time hypotheses per trie state or explicit occupancy states, score correct mixture/logsumexp consistently for target and filler, use tight duration only as a soft state-dependent model, and penalize terminal-state continuation through low-energy/interword acoustics. Scaling vocabulary or LM before fixing this overextension mechanism is expected to increase fluent hallucinations, as demonstrated by the controlled row-0 lattice.


## Canonical-phone discriminative posterior and contrastive lexical arcs (2027-01-01)

### Explicit posterior rule artifact

The next controlled bridge experiment replaced the 9,385 context-dependent Gaussian classes with a canonical-phone posterior trained only offline on the licensed continuous FLEURS adaptation rows. The artifact is not a hidden neural network and is not used as teacher fallback: it is a set of explicit arrays — input scaler, fixed PCA rotation, degree-2 polynomial expansion, quadratic coefficients, class mean/std calibration, and class names. A runtime implementation can evaluate it as deterministic arithmetic, but this is still a research hypothesis rather than an accepted final architecture.

The compact posterior artifact is `/tmp/cont-phone-posterior-pca32.pkl`: 77 canonical phone classes, 921,972 continuous frames, qdim 561, approximately 353 KiB. A 262-class canonical phone/phase variant (`/tmp/cont-phonephase-posterior-pca32.pkl`, approximately 1.2 MiB) was also trained as an ablation.

Important negative evidence: frame-level canonical-phone accuracy remains low even on train-like frames (for example `s̪` about 3.8% and `o` about 3.6%). Nevertheless sequence-level contrastive scans are informative. This discrepancy is explicitly unresolved and must not be hidden in future claims.

### Hard-neighbor controlled result

A filler/background cost was defined directly from the posterior as the best unconstrained phone explanation per frame:

```text
free_cost[t] = -max_phone posterior[t, phone]
```

A constrained pronunciation is then compared against this free-phone background. With a per-frame prior of 1.0 on the controlled hard-neighbor set, posterior correct-wins were 9/12 with mean correct-minus-wrong delta +6.8667; the older context-dependent Gaussian control won only 5/12 with mean delta -1.975. A prior sweep showed that larger priors increase margins but also increase overextension:

| prior | correct wins | mean delta |
|---:|---:|---:|
| 0.5 | 9/12 | 6.47 |
| 1.0 | 9/12 | 6.87 |
| 1.5 | 9/12 | 10.26 |
| 2.0 | 8/12 | 15.70 |
| 2.5 | 8/12 | 23.06 |

The absolute margin therefore cannot be interpreted without a duration/boundary control.

### Why canonical trie states are needed

The older context-dependent trie still encoded pause-edge or one-sided context units. The canonical experiment builds a plain pronunciation-prefix trie whose acoustic state is only the canonical center phone; word/context identity remains in the lexicon topology, not in a hidden acoustic class. The broad top-20k lexicon produces 102,770 acoustic states over 51,386 prefix nodes and 20,192 terminal words.

A first implementation produced numerically impossible values because posterior emissions were passed in `(time, phone)` order while the decoder indexes `(state, time)`. After transposing/copying emissions, the same row produced finite interpretable margins. The invalid pre-transpose artifact is superseded and must not be cited.

### Contrastive start retention

Multi-start decoding initially retained alternative word starts by raw cumulative cost. This was shown to be biased toward late starts. For example, fixed-start scans for `солнечная` gave approximately +20.31 for start 339, +19.76 for start 348, but only +8.39 for start 357; raw cumulative pruning nevertheless kept the late start. The corrected rule ranks competing starts by filler-contrastive local cost:

```text
rank = (path_cost - word_start_base_cost)
       - (filler_prefix[end+1] - filler_prefix[start])
```

This is the same quantity that determines terminal arc margin. After the correction, correct row-0 arcs became substantially less compressed, including:

- `солнечная`: start 339/end 390, margin about +14.1;
- `система`: start 377/end 414, margin about +27.4;
- `что`: start 321/end 357, margin about +32.2;
- `имени`: start 182/end 234, margin about +42.3;
- `вокруг`: start 498/end 533, margin about +21.9;
- `солнца`: start 574/end 593, margin about +13.5.

Row 1 broad diagnostic: all 10 transcript words had arcs; 9 were positive and 9 ended within ±16 DSP frames of the padded weak reference. Row 7 broad diagnostic: all 5 transcript words had arcs; 4 positive and 3 end±16. These remain diagnostics over weak padded teacher references, not final recognition accuracy.

### Energy gate and trailing silence

Center energy is dimension 30 in the ctx2 feature layout. A rolling energy-range gate lowers the per-frame prior in flat low-energy regions. This removed the previous trailing-silence hallucination: before gating, a false long `алла` arc had margin about +62.6 near the end of row 0; after prior 2.0 plus gating, trailing frame-700 short arcs were negative (roughly -8.5 to -10.2). This is a deterministic DSP rule, not neural inference.

### Robust phone occupancy

The first phone-occupancy cost used a clipped histogram whose maximum penalty was only a few units. Because the prior gives a reward every frame, stretching a final phone across many following frames could still win. The controlled scan had instead used a robust q10/q90 occupancy rule that is zero inside the central empirical range and convex outside it. Replaying that rule inside the trie gives correct local peaks and a clear decay after the true end. Examples on row 0 at prior 2.0, phone-duration scale 1.0:

- `назад` peaks at end 130/start 93 with margin +44.6 and falls below zero by end 157;
- `солнечная` peaks at end 390/start 339 with margin +16.2 and falls below zero around end 422;
- `система` peaks at end 414/start 377 with margin +28.4 and falls below zero around end 458.

This is a real improvement in local boundary shape. It does not solve overlapping adjacent words: correct arcs can remain positive into the next word because coarticulation and canonical-phone ambiguity still make the final phone a partial explanation of following speech.

### Controlled negatives and remaining bottleneck

An offline arc-duration rescoring experiment using coarse TDT-derived word-duration statistics was run at penalties 1 and 4. It did not recover the correct chain and sometimes introduced false short target-like events such as `нас`. It is therefore a controlled negative, not an adopted rule. The duration statistics themselves are coarse and quantized by TDT token timing, so they must not be treated as exact acoustic truth.

Keeping every predecessor end in bounded-gap segmental DP (`ALLPRED=1`) also did not change the first row-0 hallucinated chains. Even with strong correct arcs, DP still chooses compositional broad-vocabulary hallucinations such as `д/ц/и/реализации/алгоритм/ввели/сша/...` because the correct independent arcs overlap heavily. For example, the best independent row-0 arcs can overlap by tens of frames (`лет`, `назад`, `человек`, `по`), so strict non-overlap DP cannot assemble the true chain merely by adding correct words to the vocabulary.

This is now the sharpest formulation of the remaining continuous-decoding bottleneck:

1. posterior + robust occupancy creates strong local correct arcs;
2. those arcs are not jointly compatible because starts are often pulled into the preceding word;
3. broad compositional competitors can tile the same speech with fluent but wrong words;
4. scalar thresholds, generic Wiki LM, coarse word-duration penalties, and exact adjacency/all-predecessor DP do not solve that incompatibility.

The next required experiment is therefore joint backtrace or boundary-aware competition inside the finite-state beam itself, not larger anti-vocabulary and not another scalar threshold. A single-start backtrace decoder exists in the research library, but the contrastive multi-start decoder currently trades exact backtrace for start retention; closing that gap is a concrete implementation task.

### Joint backtrace, phone/phase posterior, and all-transition DP correction

A second implementation step restored exact joint backtrace for the single-start finite-state beam and added explicit canonical-phone occupancy to that decoder. The occupancy-aware single-start row-0 research decode takes about 5 seconds in the Python/Numba prototype, versus roughly 100 seconds for the K=4 contrastive diagnostic; this is a research implementation datapoint, not a Pure Blood runtime performance claim. The joint path is non-overlapping by construction, unlike independent terminal arcs.

The first canonical-phone joint decode still mostly hallucinated broad words, although it recovered exact `сказал` around frames 286–314. Adding filler predecessor memory is necessary because correct continuous words are often separated by several filler frames; without it, bigram context disappears whenever a short blank/coarticulatory gap exists.

The phone/phase posterior is materially better for joint segmentation even though it was mixed in fixed-boundary hard-neighbor scans. On row 0, the exact occupancy-aware joint decode with the 262-class canonical phone/phase posterior recovers the non-overlapping correct fragment:

```text
назад 104–130
сказал 286–312
что 321–336
```

This is the first time the joint finite-state decoder, rather than independent oracle arcs, recovered a multiword correct fragment of the row-0 continuous transcript. PCA64 canonical-phone decoding recovered `назад` but not `сказал что`; generic LM scale 0.05–0.2 did not further improve the row-0 chain. This does not mean the problem is solved: rows 1 and 7 remain mostly hallucinated.

Row-7 diagnosis sharply separates arc existence from joint competition. Even in the single-start occupancy decoder, correct independent arcs exist and are strong: `это` around 544–569 has margin about +22.9 and `заявление` around 604–643 about +13.8. The joint decoder nevertheless chooses fragment hallucinations such as `э`+`алла` and `гелий`/`жене` over the same speech. Thus the next bottleneck is acoustic/sequence competition, not absence of the correct lexical arcs. High LM scale is not a safe fix: at scale 0.5–1.0 row 7 produces fluent but false target-like events (`сша`, `что`) in wrong regions, reconfirming that a generic Wiki LM must not be used as a global acceptance objective.

A separate structural bug was found in the offline segmental-DP diagnostic. It iterated only explicit incoming sparse-LM bigram edges when choosing predecessors. If an edge was missing, that predecessor transition was impossible even when the acoustic path was good and even at low LM scale. Since the Wiki edge set is deliberately sparse, this made many correct chains formally impossible and invalidated part of the earlier DP interpretation. The corrected diagnostic allows every bounded-gap predecessor acoustically and uses the sparse LM only to adjust transition cost. After this correction, row-0 DP consistently recovers the correct `сказал` arc in several low-LM configurations. Allowing overlapping arcs with a simple penalty is not a solution: overlap penalty 1 creates degenerate heavily overlapping chains, while penalties 3–5 mostly return to hallucinated non-overlapping tiling with only `сказал` correct.

Current interpretation:

1. exact joint non-overlap is essential;
2. correct arcs often exist but lose to phonetically tiled fragments;
3. phone/phase posterior + occupancy is currently the best controlled acoustic representation;
4. generic LM can arbitrate only after acoustic competition is much closer;
5. the immediate implementation gap is multi-start/contrastive start retention with exact joint backtrace, plus sharper posterior training/alignment.

### Start diversity, residual scoring, and boundary refinement (2026-01-01)

The first contrastive multi-start implementation still compressed distinct word-start hypotheses because nearby starts occupied all retained slots. Row-7 `это` top-two exported starts were only one frame apart (535/534), so multi-start nominally existed but did not preserve acoustic alternatives. The implementation now treats starts within three DSP frames as duplicates. At K=4 this is a structural improvement: row 7 emits correct `это 544–569` instead of prior false `тесты 534–569`, and row 0 emits correct `назад 96–132`. It still emits many broad-vocabulary hallucinations; this is a decoder-structure fix, not final accuracy.

Residual scoring was introduced because raw posterior costs reward known phones and therefore make fragment tiling inherently attractive. For each candidate interval, the forced canonical word-path cost is compared with a duration-constrained free-phone-loop cost independently recomputed on exactly the same interval. This is not a neural runtime component; it is an explicit deterministic rule artifact. Controlled hard cases after correcting the interval computation:

- row 7, interval 543–563: `это`/`эта` residual 7.6 versus `сша` 14.4 and `тесты` 19.2 (`это`/`эта` have identical MFA pronunciation and cannot be acoustically separated);
- row 7, interval 596–646: `заявление` 38.6 versus `президент` 54.7, `мне` 62.1, `тесты` 116.7, `гелий` 182.0;
- row 0, interval 96–131: `назад` 13.3 versus `глаза` 23.4;
- row 0, interval 285–313: `сказал` 14.4 versus `сказок` 14.2 and `сказано` 34.1;
- row 0, interval 321–337: `что` 6.1 versus `уже` 30.1;
- row 0, interval 574–592: false `ан` 18.4 still beats `солнца` 23.1.

Literal correct wins are only 3/6, but two additional cases are principled near-ties requiring context (`это/эта` exact pronunciation tie and `сказал/сказок` morphology). The result supports residual scoring as a better local competition measure than raw cumulative posterior cost.

TDT/reference boundaries remain padded and unreliable. A local boundary refinement probe changes residuals materially: row-7 `это` improves from 25.3 at seed 535–569 to 7.6 at 543–563, `заявление` from 47.5 at 588–645 to 38.6 at 596–646, and row-0 `назад` from 24.0 to 13.3. Thus residual scoring is highly boundary-sensitive; acceptance cannot be based on a single seed interval.

A first residual-lattice exact-cover DP uses candidate cost `residual + word_insertion + beta*LM_transition` and speech-dependent filler. It confirms both progress and the remaining failure mode. Row 0 at phi 1.0, beta 0.2, wip 3 reconstructs correct adjacent arcs:

```text
назад 96–131 (residual 13.3)
сказал 288–319 (residual 16.0)
что 320–337 (residual 6.1)
```

The `сказал` end is overextended relative to the weak reference but remains within the ±16 DSP-frame diagnostic tolerance. Other configurations prefer the spanning morphological competitor `сказано 284–328`; beta 0.2 is important because it favors the correct `сказал → что` chain, while very low LM weight often selects `сказано`. This is evidence that residual+LM joint decoding can arbitrate morphology, but the same rows still contain many false broad words (`бельгии`, `лишь`, `артист`), so precision/OOV remains unsolved.

Row 7 residual DP can select correct `это 544–569` in multiple configurations. At phi 0.8, beta 0.5, wip 5 it emits `нам`, `что`, `людей`, `это` and rejects trailing fragments, but still does not recover `заявление`. At higher LM weight it can instead hallucinate fluent long words (`поэтому`, `сегодня`). The correct `заявление` arc exists in the residual lattice (596–646, residual 38.6), yet loses the global objective to fragment tiling or filler. The direct same-interval acoustic comparison strongly favors `заявление` over long false competitors, so the remaining problem is global sequence/coverage calibration rather than absence of the correct candidate.

A first absolute center-energy filler replacement removed leading low-energy false short arcs, but it also changed global economics enough that correct `сказал → что`/`это` sometimes lost to overextended variants. It is therefore not adopted yet. The rolling-range speech measure used in the initial lattice is saturated and must not be treated as a robust energy gate.

Controlled conclusions:

1. start diversity is necessary; nominal K>1 without diversity is insufficient;
2. residual scoring is more interpretable than raw posterior margin and strongly separates correct long words from same-interval long competitors;
3. exact-cover residual DP can now recover `назад → сказал → что` and `это` without hidden neural inference;
4. positive word insertion cost can favor spanning morphological hallucinations such as `сказано`; filler/LM calibration must be joint, not scalar;
5. long-word coverage remains unsolved because `заявление` has high absolute residual even when it dominates direct same-interval competition;
6. generic Wiki LM still must not be used as an unrestricted acceptance objective.

Next experiment: improve the acoustic posterior/context representation and explicit free-loop/OOV background rather than tuning scalar thresholds further. In particular, the residual baseline must become more discriminative for long reduced speech and must not allow fragments such as `вне`/`мне` to tile `заявление` cheaply.

### Phonotactic free-loop correction and filler posterior controls (2026-01-01)

Follow-up inspection of the free-phone background exposed two implementation defects. First, the background could close a phone and immediately reopen the same phone, resetting occupancy and bypassing the duration constraint. Second, it could concatenate phonotactically impossible or extremely rare phone sequences, making the background artificially strong. Both defects inflate forced-word residuals. The controlled correction disallows same-phone restart and uses an explicit lexical phone-bigram finite-state constraint derived from the pronunciation lexicon.

A frequency-weighted phone-bigram variant uses the corrected sparse Wiki unigram distribution as offline evidence. At transition scale 0.5, hard-case residual competition improves in a meaningful way: `сказал` 12.3 slightly beats `сказок` 12.7, while `сказано` is 32.9; `назад` improves to 6.9 versus `глаза` 16.7; `что` improves to 3.0 versus `уже` 26.9. At scale 1.0, `заявление` improves to 27.3 versus `мне` 39.4, `президент` 44.8, `тесты` 101.8 and `гелий` 161.8. These are controlled same-interval diagnostics, not acceptance thresholds.

Residual exact-cover decoding after the weighted-phonotactic update remains mixed. Row 0 still often selects spanning `сказано 284–328` instead of the correct `сказал → что` chain. This is not explained by the Wiki bigram: `сказал→что` costs 1.246 and `сказано→что` 1.395, so context is nearly neutral; positive word insertion cost additionally penalizes the correct two-word chain. Setting word insertion cost to zero does not solve the problem because earlier context is already wrong and fragments remain acoustically cheap. Thus wip is not the main corrective variable.

A separate controlled test merged length-marked consonant classes (for example `z̪ː` into `z̪`) by max-pooling calibrated posterior scores. This improved some same-interval residuals (`заявление` 33.2→29.3 and correctly flipped `сказал` above `сказок`), but direct finite-state decoding became worse on row 0 and only mixed on row 7. Max-pooling multiple calibrated class outputs creates a multiple-hypothesis bias; it is therefore not adopted. A train-time merged class model remains a possible future controlled experiment, but inference-time max merging is a negative result.

Two filler-aware explicit posterior variants were trained offline as research artifacts. One uses generic all-speech filler frames; the other uses 45,850 low-energy teacher-blank frames extracted in the exact ctx2/off14 feature layout. The blank-filler model is explicitly exported coefficients, not a hidden neural runtime. In hard cases with filler switch cost 2 it preserves the correct trend: `это/эта` 7.1, `заявление` 31.4 versus `президент` 48.9 and `гелий` 180.0, `назад` 7.6 versus `глаза` 17.5, `сказал` 11.9 versus `сказок` 12.0, and `что` 2.8 versus `уже` 26.6. The crucial overextension test remains negative: spanning `сказано 284–328` residual 10.8 is still cheaper than correct `сказал 284–313` 11.9 plus `что 320–337` 2.8 once word-insertion/context effects are included. Filler does explain leading/trailing low-energy frames, but the stolen inter-word transition is high-energy/coarticulatory and is not rejected as silence.

Forced-phone mismatch analysis explains why the spanning competitor survives: in `сказано`, the `n̪` portion is strongly matched over 11 frames and even extends into the transition toward `что`; the final weak vowel costs too little to overturn the strong earlier evidence. Conversely, correct `что` has usable but imperfect posterior evidence. The bottleneck is therefore not simply missing silence modelling. It is the lack of a boundary/cross-word transition constraint and the lack of reliable preceding lexical context (`аристарх` is outside the corrected Wiki top-20k vocabulary and was not part of the compact controlled lattice).

Controlled conclusions:

1. disallowing same-phone restart is a necessary correction to the free background;
2. weighted explicit phonotactics improve same-interval morphology discrimination and long-word competition;
3. they do not solve cross-word overextension or fragment tiling by themselves;
4. blank/filler posterior is useful for silence but insufficient for high-energy coarticulatory boundary stealing;
5. inference-time max-merging of length-marked posterior classes is not adopted;
6. the next implementation priority is active-state/beam pruning over the broad lexicon plus explicit boundary-transition scoring, not further scalar wip/phi tuning.

The compact row diagnostics remain oracle-enriched because rare correct words such as `заявление` were explicitly inserted into the small lattice. This is valid for testing whether the decoder can represent and rank the correct arc, but it is not a broad-vocabulary runtime accuracy claim.

### Active-state rank-beam pruning over the broad lexicon (2026-01-01)

Exact breadth-first search over the full corrected Wiki top-20k trie is too slow for iterative validation (about 90 s/row in the Python/Numba research prototype). The first pruning attempt used raw cumulative cost and failed for a structural reason: hypotheses at different depths and positions are not comparable. The corrected experiment prunes by the same contrastive rank used for start-diverse insertion, namely accumulated local acoustic cost minus filler cost over the hypothesis interval.

Width-20 rank pruning is too narrow and loses correct controlled structure. Width 25 is the first useful controlled point. On the controlled top-1000 row-0 lattice it reduces decode time from about 11.5 s unpruned to 1.85 s while retaining inspected correct arcs (`назад 96–132`, the `сказал`/`сказано` competition around 285–329, and `что` candidates). Widths 30–35 retain the same qualitative structure at higher cost. An active-child-list expansion was also implemented so pruned inactive states are not rescanned for self-loop/advancement. It is output-identical in the controlled test and gives only a small additional speedup at width 25; the main speedup is rank pruning, not the active-list representation.

The important validation is broad-vocabulary survival, not direct output quality. With the full corrected Wiki top-20k lexicon (154,155 trie states), width-25 rank pruning decodes row 0 in 6.20 s and row 7 in 16.00 s. Row 0 retains correct `назад 96–132`; row 7 retains correct acoustic homophone `эта 544–569` at the `это` interval (`это` and `эта` have identical MFA pronunciation). Relative to the prior exact broad diagnostic at about 90 s/row, this is roughly 5.6–14.5× faster depending on row while preserving the inspected correct arcs. These are research-prototype complexity measurements, not Pure Blood runtime performance claims.

Direct broad output still contains many hallucinated words, so pruning is not an accuracy or OOV solution by itself. It is adopted only as a validated search-space reduction that makes further boundary/posterior experiments practical. Detailed command-level evidence is stored in `results/posterior-active-beam-pruning.txt`.

### Posterior calibration, corrected TDT durations, and exact-context evidence (2026-01-01)

A duration-supervision bug was confirmed in the continuous teacher extraction: TDT `duration` is the encoder-frame skip to the next forced event, so piece intervals must use `frame+duration`; the earlier `frame+1` approximation systematically compressed phone/piece supervision. Corrected off22 continuous-allocation extraction is mixed globally but reverses the important `сказал`/`сказано` overextension competition in controlled diagnostics. It is currently the best research supervision variant, not final adoption evidence.

A second calibration root cause was isolated. The rolling-energy code incorrectly used column 30 (first center cepstral coefficient) instead of center energy column 43. Correcting the index is necessary, but it showed that the blanket energy/prior reward was acting as an uncalibrated coverage reward: prior 1.0 gives empty output, prior 2.0 creates artificial overextension pressure, and prior 3.0 worsens hallucinations. That reward is therefore rejected. Explicit ridge-posterior scores are now scalar-calibrated as log-softmax research artifacts, and constrained free-loop normalization uses explicit phone-duration/phonotactic costs. With duration-corrected off22 PCA64 posterior, controlled residual decoding recovers correct adjacent `сказал → что` on row 0 and correct `это` on row 7, while false broad words remain.

The broad-beam lexicon had a separate structural recall bug: rare extra words were not always inserted, and terminal IDs could exceed the sparse-LM arrays. Thus words such as `приветствовал` were physically absent or invalid in some prior broad diagnostics. Width-100 row-7 beam evidence shows that `заявление` candidates are nevertheless recallable around 602–650/657 when search is widened, but with negative margins; this is a search+normalization problem, not merely a missing terminal. Exact-marginal width-50 beam confirms strong correct `президент` arc recall but still misses `приветствовал` entirely even though forced exact-context scoring overwhelmingly favors it on the reference interval; this isolates long-word search/candidate generation as a separate bottleneck.

Frame-level interword boundary classification is a controlled negative: high-energy positive boundaries are recognized only about 21–24% of the time, so boundary evidence must be sequence/phone-pair aware. A new exact triphone/phase posterior (4,627 explicit classes, count threshold 50, no neural runtime component) strongly improves forced hard-case competition when citation-edge units are backed off and exact context is context-normalized. At interpolation beta 0.25, correct controlled winners include `это`, `заявление`, `назад`, `сказал`, and `что`; false fragment `ан` still beats `солнца`. Exact full-context trie decoding is not yet implemented or validated.

Detailed measurements and limitations are stored in `results/posterior-calibration-duration-exact-context.txt`. These results are still offline research validation, not Pure Blood runtime accuracy or performance claims.

### Tokenizer-piece pivot, normalization root cause, and internal-blank structure (2026-01-01)

Phone-level supervision was found structurally unreliable: teacher TDT exact `frame+duration` boundaries exist only for BPE tokenizer pieces, so phone boundaries inside pieces were artificially allocated. Frame-independent canonical phone posterior accuracy was only about 0.11 top-1 (per-exact-key ~0.03–0.04), meaning further beam/DP repair on phone units was not principled. The main controlled path was therefore switched to compositional tokenizer-piece units, where teacher timing is exact.

Measured piece-level evidence:

1. Piece/phase frame extraction over 1341/1341 licensed CC-BY-4.0 train rows gives 877 canonical pieces (52,248 context keys), with three deterministic spectral-flux-refined phases per piece. The corrected Wiki top-1000 vocabulary uses 309 distinct pieces, all present in training data; only six have under 100 frames. All 1000 words encode with zero missing pieces.
2. Frame-independent quadratic PCA64 explicit posterior frame top-1 accuracy is 0.181 at piece/phase level (NLL 5.17 over 2632 classes), versus 0.111 at phone level on the same feature extraction design. This is still weak in absolute terms, but validates that piece-level supervision is less noisy than artificially allocated phone supervision.
3. Forced piece-chain competition on validation row 7 (speaker-disjoint; research diagnostic, not runtime accuracy): on the exact teacher interval 298–446 the correct chain `сша+джордж+буш` wins with a large margin (−278.1 versus −223.6 for the best false chain `азербайджан+буш`); on 590–670 correct `заявление` wins (−57.7 versus −53.2). On 462–542 correct `приветствовал` loses badly to false `государства` (−56.7 versus −90.6), and on short interval 574–590 correct `это` loses to false `буш`. Correct chains are therefore competitive only where pieces are spectrally distinctive; vowel/reduced pieces remain weak at frame level.
4. Class-count weighting ablation (CWEXP 0 versus 0.5) does not change the `приветствовал` failure (−55.6 versus −88.4), so rare-piece underweighting is not the root cause.

Two structural root causes were identified and measured:

1. Row-content-dependent normalization. Energy and cepstral statistics were z-scored per row; validation row 7 is one-third silence, so its silence frames sit at energy z about −0.05 while train-row low-energy filler frames are at median −0.72. The filler class therefore never saw validation-like silence: calibrated filler log-probability in leading silence is −10.83 versus best-piece −2.1, and filler ranks 1158/2632 there. Speech-anchored normalization (statistics estimated on high-energy frames only, energy clipped at −3 z units) makes row-7 leading silence −1.22, matching the train silence floor −1.5, with speech near 0 in both. This is an explicit deterministic DSP rule and is being validated as a controlled retraining.
2. Teacher blanks inside words are the dominant structure, not an edge case: 61.3% of multi-piece training words contain an internal teacher blank, and 509/7712 non-word-initial pieces directly follow one. Internal blank durations are long (mean 13.7 DSP frames, q50 16), not micro-transitions. Row-7 examples: blank 314–330 inside `сша` before fricative piece `ша` has energy 0.57, higher than surrounding speech — it is frication acoustics, not silence. Because a blank inside a word adds roughly 5–8 cost units per frame for 8–16 frames when no lexical unit explains it, unmodelled internal blanks add 40–130 spurious cost to correct chains; this matches the measured 33–55 unit `приветствовал` gap. Naive midpoint gap-splitting of high-energy blanks into adjacent pieces was implemented and trained, but it contaminates piece classes because blank occurrence and length vary across instances of the same piece.

The controlled structural experiment now in progress trains on clean teacher-aligned piece intervals (no gap splitting) with an explicit `<filler_high>` acoustic class trained on high-energy blank frames, and evaluates correct-versus-false chains where internal blank positions are optional lexical variants. This tests whether blanks must be their own compositional unit rather than being absorbed into piece acoustics. Results will be recorded here before any beam-level adoption; decoder-level optional blank states remain the fallback if variant-based blanks are insufficient.

Controlled outcomes of the blank-structure experiments (validation row 7, forced piece-chain comparisons on exact teacher intervals; research diagnostics only):

1. Optional blank units (explicit `<filler_high>` class trained on high-energy blank frames, positions as lexical variants) improve correct chains substantially: `приветствовал` on its exact interval improves from +0.8 (no blank modeling) to −37.3, and `заявление` on 590–670 flips from loser (−27.7 versus −32.2) to winner (−47.9, best of all chains). This confirms quantitatively that unmodelled internal blank acoustics were a major correct-chain penalty.
2. However, optional blank units are a flexibility cheating channel: chains with more pieces have more optional blank positions and can route around mismatching acoustics. In the oracle-vocabulary beam the long word `международного` tiles even pure leading silence. Fragment chains such as `государства+государства` exploit this in forced comparisons as well. Variant-based optional blanks are therefore not adoptable without an insertion-cost/blank-discrimination redesign.
3. The competing full-assign design (internal blank frames assigned entirely to the following non-word-initial piece, treating closure/frication as part of the piece onset) does not solve the problem either: frame top-1 is slightly worse (0.1905 versus 0.195 for clean pieces), correct `сша+джордж+буш` degrades on its best interval (−172.4, now behind a false fragment chain), and `приветствовал` improves only partly (−46.8, still behind three false chains).
4. Broad-vocabulary beam decoding with the best current model (speech-anchored normalization, clean pieces) still tiles the entire row with fluent hallucinations (`базирования/авторов/конференции/...`), including leading silence. Filler cost direction is now correct (silence 5.7 versus speech 8.7 cost units per frame) but insufficiently sharp, and the frame-independent posterior allows some piece chain to fit noise. This is the central open OOV problem, not a threshold issue.
5. Consistent positive result across all structural variants: spectrally distinctive correct chains win forced comparisons on exact intervals (`заявление` wins in every variant; `сша+джордж+буш` wins in clean-piece variants). Reduced/vowel-heavy pieces (`вет`, `это`) remain the weakest link.

Current hypothesis under test: frame-independent quadratic posterior capacity is limited by temporal context width (ctx2 = ±20 ms captures too little of 120–240 ms pieces for position-in-piece and coarticulatory discrimination). A ctx4 extraction/training controlled comparison is running. If wider context does not materially improve frame accuracy and forced correct-chain margins, the remaining alternatives are explicit sequence-model decoding (piece-internal duration/order constraints already present in the trie) or accepting that single-frame spectral overlap of Russian reduced vowels bounds this representation and reporting that limit honestly.

Controlled outcomes of the capacity/model-family investigation (validation row 7, correct-class rank of the true piece/phase label on frames inside teacher-aligned intervals; lower is better, 2631-2633 classes):

1. Measured correct-class validation ranks are catastrophically high across every tested variant: quadratic posterior cepstra-ctx2 median ranks 592-2452, wider temporal context ctx4 318-2461, phase-merged classes 48-744 of 878, mixture-of-diagonal-Gaussians generative emissions 55-2284, log-mel filterbank frontend 108-2289. Correct classes sit 3-11 log units per frame below the best wrong class inside their own teacher-aligned intervals.
2. The wider-context experiment is a clean overfitting control: ctx4 raises training frame top-1 from 0.195 to 0.268 (+38%) while validation ranks do not improve at all. The training-accuracy gain therefore does not reflect transferable acoustics.
3. Covariate-shift refutation: validation frames of correct pieces are statistically inside the training class distributions (mean abs z approximately 0.4-0.5 per dimension, all within normal range), so the failure is not a train/validation feature mismatch. Training-frame ranks of the same classes are also mediocre for reduced-vowel pieces (medrank 50-206 on train for sha/eto/pri), while distinctive pieces rank 1-2 on train yet degrade to 108-2289 on validation.
4. Generative mixture-Gaussian emissions do not fix discrimination either and additionally show the classic silence pathology: silence frames receive higher log-likelihood from speech-piece classes than any correct silence treatment allows (positive likelihoods, uniform flatness across 2526/2631 classes in silence for the mel posterior). GMM forced comparisons preserve the same pattern as the quadratic model (zayavlenie wins, distinctive chains competitive, reduced-vowel words lose).
5. Interpretation: frame-independent classification among ~2600 fine-grained piece/phase classes is intrinsically crowded in Russian reduced-vowel acoustics; no model family or feature refinement within the frame-independent paradigm crosses this ceiling. Classic recognition never relied on frame-level correctness either: sequence integration, duration, lexicon and language-model constraints must carry the disambiguation. Forced chain comparisons confirm that integration partially rescues correct chains (spectrally distinctive chains win despite negative per-frame margins because wrong-class winners are inconsistent across frames), but reduced-vowel chains still lose 0.5-1 units per frame to fluent fragment tiling.
6. Consequence for the roadmap: further frame-level emission refinement has strongly diminishing returns. The evaluation focus shifts to the actual target gate metric — continuous command recognition with a realistic non-oracle lexicon, measuring coverage/false-accept tradeoffs of sequence-constrained decoding, including which lexicon entries are spectrally distinctive enough to satisfy the acceptance gates. Fragment-tiling suppression must come from legal sequence-level evidence (duration, lexicon completeness, bigram costs), not from hoping for better frame posteriors.

### Isolated-command comparison and 100-word scaling blockage quantified (2026-01-01)

Direct comparison on the identical licensed speaker-disjoint MSW distinct-50 heldout instances (400 rows, 50 words) used by the DTW baseline:

| recognizer | isolated heldout top-1 | note |
|---|---:|---|
| whole-word instance DTW baseline | 0.96 first-stable accuracy | trains on in-domain citation-form clips |
| teacher-derived piece/phase posterior chains, exact-cover duration-aware forced alignment | 0.0704 | trained on continuous FLEURS speech |
| teacher-aligned compositional piece mean-trajectory templates, DTW | 0.0494 | same continuous training domain |

Two independent causes are separated by this experiment. First, posterior bottlenecks discard the spectro-temporal detail that makes holistic template matching discriminative: compressing each frame into class posteriors loses the information even before sequence decoding. Second, the teacher-derived units are trained on continuous reduced speech while MSW clips are citation-form isolated words, a domain mismatch the DTW baseline does not face. These results do not refute teacher knowledge extraction as such — teacher exact alignment, the piece inventory, duration statistics and blank structure remain the supervision backbone — but they do refute frame/sequence classification over teacher-derived units as the recognition core for the command gate.

100-word scaling blockage quantified on validation (800 rows, 100 words, whole-word template system): raw accuracy 0.7125-0.7775 depending on variant, top-5 truth coverage 0.93875. A reject-threshold sweep over distance/margin operating points found no point with false-accept rate below 5% at any coverage — the correct/wrong distributions overlap too much at this vocabulary size. Error analysis shows diffuse confusion: 70/230 errors (30%) are Levenshtein-neighbor morphological confusions across 50 distinct pairs, so even perfect minimal-pair discrimination would only raise accuracy to approximately 0.80. There is no single dominant failure class; discrimination must improve fundamentally, not incrementally, before scaling beyond 50-100 words can meet the stated gates. The acoustic information is present in the signal (humans rarely confuse these pairs in citation form), so the loss is in feature resolution and alignment quality — candidate directions for the next iteration are discriminative rescoring within the top-5 candidate set (truth coverage 0.94 leaves headroom), per-region discriminative weighting of DTW cost, or richer filterbank-resolution template features.

### Teacher-oracle separability measurement: the decisive representation-gap evidence (2026-01-01)

The capstone measurement of the acoustic-research arc. Encoder-output activation traces (512-dimensional, recorded offline by the instrumented research-only teacher copy, never used at recognition runtime) were collected frame-wise for tokenizer-piece classes using teacher-exact forced TDT boundaries on 150 training rows. Frame-wise nearest-centroid cosine classification was then measured:

| measurement | frame top-1 | median rank of correct class |
|---|---:|---:|
| teacher encoder representation, training frames | 0.83-0.94 for the same hard pieces | 0 |
| teacher encoder representation, speaker-disjoint validation frames (3900 frames, 77 rows) | **0.66** | 0 |
| explicit 15-dimensional cepstral quadratic posterior, same pieces, validation | approximately 0-0.05 | 200-2400 of 2632 |

Interpretation is unambiguous. The acoustic knowledge needed to discriminate the piece inventory frame-wise exists, is linearly separable in the teacher's encoder representation, and generalizes across held-out speakers. The failure of every explicit-rule variant measured in this document is therefore not absence of extractable knowledge and not speaker overfitting: it is a representation-power gap. The encoder combines fine spectral resolution, long temporal context, and deep nonlinear computation; shallow explicit DSP features (compressed cepstra, frame-independent quadratic or Gaussian models, duration-normalized trajectories) cannot express the same decision structure. Under the hard project constraint of no neural inference in the runtime, full extraction of teacher knowledge is impossible in principle; what remains extractable is partial — alignments, unit inventory, duration/blank structure, and sequence-level constraints — which is exactly what the evidence in this document shows helping (structure) and what it shows failing (frame-level discrimination).

Consequences for the roadmap, stated plainly: (1) the command-gate recognition core should remain instance-template DTW, whose holistic matching uses more of the signal than any classification bottleneck; (2) teacher-derived assets are most valuable where they do not require frame discrimination — segmentation, alignment supervision, duration/blank modeling, compositional scaling, and rejection calibration; (3) the open question of how much of the 0.66-oracle gap richer explicit DSP (full-resolution filterbanks, longer explicit temporal context, nonlinear explicit features) can close without neural computation is the one remaining acoustic research direction, and it is bounded above by the oracle measurement reported here.

### Root-cause chain completion: speaker variability is the scaling wall (2027-01-01)

Controlled minimal-pair experiments on the licensed MSW train/validation speaker-disjoint splits (six confusion pairs dominating the 100-word error analysis: byl/bylo, kotoryy/kotorye, eta/eto, nasha/nashey, byla/bylo, byt/budet), nearest-neighbor DTW over all 80 train instances per word:

| controlled variant | binary pair accuracy |
|---|---:|
| compressed 13-coefficient cepstra | 0.615 |
| full-resolution 26-band log-mel | 0.604 |
| warping band 2/4/8 | no effect (identical) |
| DTW + duration-difference penalty alpha 2/5/10 | 0.594-0.635 |

Feature resolution is refuted as the bottleneck: full-resolution mel does not help at all. Duration information exists in the templates (byl mean 33.8 versus bylo 40.8 trimmed frames) but overlaps heavily and cannot carry discrimination. The decisive measurement is direct: mean cross-speaker within-word DTW distance for byl is 5.91 while the mean between-pair distance byl-bylo is 7.13 and within-word bylo-bylo is 6.77 — the discrimination signal (about 1.2 distance units) is five times smaller than the speaker-variability noise (about 5.9-6.8). Nearest-neighbor decisions depend on minimum distances, so overlap is even worse than the means suggest. This is the quantitative completion of the root-cause chain: instance-template matching cannot factor out speaker variability, and speaker variability swamps exactly the fine phonetic distinctions that scaling to large vocabularies requires. The teacher encoder solves the same problem through trained speaker/channel invariance (the 0.66 oracle measurement above), which is precisely the neural computation the runtime constraints forbid. Classic explicit speaker normalization (VTLN-style frequency warping) remains formally untried, but published results for it in classical systems are typically 5-15 percent relative improvement — nowhere near the five-fold signal-to-noise gap measured here.

Final synthesis of the acoustic research arc, with the evidentiary chain complete: (1) acoustic knowledge sufficient for fine-grained discrimination exists and generalizes across speakers (teacher-oracle 0.66); (2) it is not extractable into shallow explicit features because of the representation-power gap; (3) the strongest legal recognition core (instance-template DTW) scales to roughly 35-50 acoustically distinctive words meeting the stated gates, but is blocked at 100 words by speaker variability with a measured signal-to-noise ratio of about 0.2; (4) therefore the originally hoped scaling path to 250-1000 words at the stated gates is not achievable within the hard constraint set (no neural inference, explicit rules only) unless vocabularies are restricted to spectrally distinctive long words and phrases; this is a measured negative result, not a lack of iteration: every hypothesis in the chain was tested with controlled experiments on licensed speaker-disjoint data and the negative results are themselves the evidence.

### Causal normalization boundary for streaming runtime (task 70 documentation, 2027-01-01)

The speech-anchored normalization used throughout the extraction/evaluation pipeline (cepstral mean/variance estimated on high-energy frames of the whole utterance, energy floor clipping) is deliberately non-causal: it uses statistics of the entire utterance including future frames. For the streaming runtime this is a hard boundary that must be stated honestly:

1. Per-utterance cepstral mean normalization (CMVN) is the speaker/channel adaptation mechanism of the template system. Removing it degrades cross-speaker matching because raw cepstral offsets differ across recording conditions; the normalization is part of why templates transfer at all.
2. A strictly causal runtime cannot compute utterance statistics before the audio arrives. The implementable options are: running estimates with exponential moving average (biased at utterance onset, converging after roughly 1-2 seconds of speech), estimates frozen from previous utterances of the same session/speaker (correct for voice-input usage where the same user speaks repeatedly), or a hybrid where the first frames are recognized against unnormalized or prior-frozen statistics and re-scored once the estimate converges.
3. The evaluation numbers in this document that rely on whole-utterance statistics therefore measure the batch/offline ceiling, not the streaming floor. The streaming latency results reported for the 35-command system used the Pure Blood runtime's own causal pipeline (per-utterance CMVN within the bounded streaming buffer), which is causal-valid only because the buffer is bounded and re-normalization is internal to each hypothesis window; this should be re-verified explicitly whenever the normalization design changes.
4. Incremental DTW cache design boundary: since normalization depends on accumulating statistics, cached DTW state computed under an earlier normalization estimate becomes inconsistent when the estimate is updated. Correct incremental designs must either freeze normalization per hypothesis at hypothesis creation, or recompute cache entries after statistics updates (bounded cost only if updates are infrequent), or use normalization-invariant features for the incremental pre-selection stage and normalized features only for final rescoring. The freeze-per-hypothesis design is the only one that is both strictly incremental and exactly consistent, at the cost of hypotheses started at utterance onset using slightly stale normalization.

### Tempo-robustness measurement-methodology correction (2027-01-01)

The digital tempo stress variants in the robustness evaluation are generated by naive waveform resampling (`resample_linear`), which compresses time and shifts all frequencies by the same ratio — tape-speeding, not tempo. Natural fast speech does not shift formants or pitch that way; its dominant acoustic effects are shorter durations, reduction, and stronger coarticulation. A controlled feature-level pure time-scaling experiment (spectrum preserved, duration compressed) on the minimal-pair binary task shows DTW accuracy degrades only 0.625 to 0.594 at 1.25x and 1.5x, confirming that template DTW is largely tempo-invariant as theory predicts. Therefore the measured digital-fast degradation (heldout 0.906 to 0.715 at 1.2x) mostly measures frequency-shift sensitivity, not tempo sensitivity, and overestimates the product's weakness to natural fast speech. The honest product-relevant conclusion is twofold: true tempo is a smaller risk than the digital fixture suggests, while frequency-shift/VTLN-type variation is a larger one — consistent with the speaker-variability scaling wall measured above, since tract-length differences act like small frequency warps. A correct natural-fast evaluation requires natural fast speech data; the digital fixture should be relabeled as frequency-shift stress rather than tempo stress.

### VTLN-style frequency-warp probe: controlled negative (2027-01-01)

Motivated by the frequency-shift sensitivity identified above and the warp-like nature of tract-length variability, a VTLN-style probe was run on the minimal-pair task: mel filterbank center frequencies warped by factors 0.88-1.12, per-instance warp selection by globally best match cost across both candidate words (the non-cheating protocol — a single warp per instance, not per word hypothesis). Result: warp selection does not improve discrimination (0.562 versus 0.594 fixed-warp baseline). Together with the speaker-variability measurement this closes the last classical explicit-normalization hypothesis: the within-word variability that swamps minimal-pair discrimination is not primarily a simple uniform frequency warp — it is the full nonlinear complexity of speaker-dependent articulation, which is exactly what trained neural invariance captures and shallow explicit normalization cannot. The acoustic evidentiary chain is now complete with no untried classical hypotheses remaining: every stage of the failure has a measured controlled explanation, and the scaling wall is a measured property of the constraint set rather than an engineering gap.

## OWNER-JAN01 symbolic extraction experiment: sparse decision tables and encoder distillation (2027-01-01)

Per the owner directive of 2027-01-01, a new experiment family was run that does not repeat the failed shallow quadratic/GMM/template/VTLN variants: sparse discriminative partitioning (decision trees / decision tables) over rich explicit features, and offline teacher-encoder distillation, with the encoder used strictly as offline oracle supervision and never as a runtime input. All fitting on licensed speaker-disjoint train rows only; validation rows untouched by fitting.

### Experiment SE-1: sparse decision trees, minimal-pair segmental contrasts

Protocol: six confusion pairs, MSW speaker-disjoint splits, segments duration-normalized by resampling to 24 frames x 26 log-mel bands (624-dimensional explicit segmental vector — auditable DSP, position-aware, exactly the kind of feature frame-independent models cannot use). Decision trees of depth 3/5/8/12/unlimited, min leaf 4, binary per pair, 16 validation rows per pair:

| depth | train acc | validation binary acc |
|---|---:|---:|
| 3 | 0.68-0.89 | 0.604 total |
| 5 | 0.86-0.95 | 0.583 |
| 8 | 0.92-0.96 | 0.573 |
| unlimited | 0.92-0.97 | 0.583 |
| gradient boosting (100 x depth3) | — | 0.562 |

Comparison: instance-template DTW baseline on identical pairs and split scored 0.615; chance is 0.5. Interpretation: sparse nonlinear partitioning does not beat holistic template matching, and the enormous train-validation gap (0.95 train versus 0.5 validation on several pairs) confirms the measured root cause once more from a new angle — trees eagerly fit speaker-specific artifacts of the 80 train speakers that do not transfer. The failure is speaker generalization, not model capacity. A complexity/accuracy curve exists here in explicit form: validation accuracy is flat-to-declining in rule complexity while train accuracy rises — the curve shape of pure overfitting.

### Experiment SE-2: encoder-activation distillation into explicit features

Protocol: teacher encoder output activations (512 dimensions per encoder frame, 25 ms) are oracle targets; inputs are explicit mel-filterbank features aligned at the same frames (encoder frame f maps to DSP frame 4f-22). Ridge linear regression and MLP nonlinear oracle reference fitted on 80-120 FLEURS train rows, evaluated on the speaker-disjoint validation-88 rows (never fitted). Correlation per encoder dimension, top-variance dimensions:

| input features | method | mean val corr (top 20 dims) | best dim |
|---|---|---:|---:|
| mel +-2 frames (50 ms context, 140 dims) | ridge linear | 0.25 | 0.32 |
| mel +-2 frames | MLP 256-hidden nonlinear oracle | 0.19 | 0.37 |
| mel +-10 frames (210 ms context, 588 dims PCA96) | ridge linear | 0.248 | 0.41 |
| mel +-10 frames | MLP 256-hidden nonlinear oracle | 0.262 | 0.45 |

Two decisive facts: (1) even the best single encoder dimension is only ~0.45-correlated with the best achievable explicit-feature predictor — about 20 percent of variance — and the mean is far lower; the discriminative content of the encoder is distributed across all 512 dimensions, so the predictable fraction of the encoder state is small. (2) Nonlinear methods never beat linear ones on validation, and wider explicit temporal context helps only marginally. That combination is the strongest possible form of negative evidence: the bottleneck is not that the mapping is too complex to fit — it is that the information is not present in shallow time-frequency features at all. The encoder's speaker-invariant, context-integrating computation extracts structure that does not exist in any per-frame or short-window explicit measurement of the signal; it is synthesized across hundreds of milliseconds by trained nonlinear integration. This is now measured, not inferred: sparse decision tables over explicit features cannot reproduce encoder activation partitions because even oracle nonlinear regression cannot.

Honest caveat recorded: correlation with raw individual dimensions is a strict test — the encoder basis is arbitrary. The fairer end-to-end test is direct frame-wise piece classification from the same explicit features, which is exactly what the quadratic/GMM/HGB family measures; those results (validation correct-class ranks 200-2400 for quadratic, HGB pending below) close the same chain from the classification side.

### Experiment SE-3: frame-wise classification among frequent pieces — all families at chance on the balanced task (2027-01-01)

Direct paired comparison on identical data: the 300 most frequent canonical piece/phase classes of continuous FLEURS Russian, 400 balanced frames per class, PCA64-whitened mel +-2 features, held-out training frames (same speakers — the easiest possible test):

| model family | train-held top1 | on-train top1 |
|---|---:|---:|
| diagonal quadratic Gaussian posterior | 0.009 | — |
| histogram gradient boosting (sparse nonlinear partitioning, 250x63 leaves) | 0.003 | 0.004 |
| full linear logistic regression | 0.010 | — |

Chance is 1/300 = 0.0033. Everything is at or near chance — including on the training data itself, which rules out overfitting as the explanation and proves genuine class overlap. The direct measurement of that overlap: the most frequent classes are phases of the ultra-short function-word pieces ▁в/▁и ("in"/"and"), and the mean-vector distance between ▁в#p1 and ▁и#p1 is 0.83 while the within-class per-dimension spread is ~1.5 (total spread norm ~18 across 140 dimensions). Reduced function words in continuous speech are acoustically nearly identical modulo coarticulation — the discrimination information is carried almost entirely by neighboring-context effects distributed across the whole spectral-temporal pattern, not by any frame-local measurement. Two further structural facts complete the picture: (1) HGB cannot even fit the training data in PCA-rotated space (0.004 on-train) because axis-aligned sparse thresholds are maximally inefficient in rotated representations — the auditable-sparse-rule format the extraction was supposed to produce is structurally the weakest possible match for spectral-shape data, where every discriminative direction is a rotated linear combination; (2) full linear logistic regression is the best of the frame-wise families and still near-chance, so the missing structure is not linearly present in frame-local features at all.

### Synthesis of the OWNER-JAN01 symbolic extraction experiment (2027-01-01)

The owner-directed experiment family is now complete with paired controlled measurements at every level of the task hierarchy:

| level | sparse/explicit method result | reference |
|---|---|---|
| binary minimal-pair segmental discrimination | decision trees 0.57-0.60, flat/declining complexity curve, train 0.95 = speaker overfitting | DTW instance templates 0.615 |
| frame-wise piece classification, frequent continuous-speech classes | all families near chance (0.003-0.010), including on-train | teacher encoder oracle 0.66 validation |
| encoder activation distillation into explicit features | nonlinear <= linear everywhere; best dim corr 0.45, mean 0.25 | perfect distillation would be ~1.0 |

The three measurements triangulate one conclusion with independent methods: the teacher encoder's speaker-invariant phonetic knowledge is not recoverable from explicit shallow DSP features by any fitting method — not because the mapping is too complex (nonlinear never beats linear), but because the information is not present in frame-local or short-window explicit measurements. The encoder synthesizes it through trained nonlinear integration over long temporal context, which is precisely the neural computation the pure-rules runtime constraint forbids. Per the owner directive this is documented quantitatively as a measured empirical failure of the extraction formulation — not a claim of universal mathematical impossibility (a proof would require bounding all possible explicit feature constructions, which is not what was tested; what was tested is the strongest practical sparse/partitioning/distillation methods the directive named).

Required comparative measurements, consolidated from this document's existing validated artifacts:

| system | accuracy | false accepts | CPU/audio | RSS | TTFP/word-end p95 |
|---|---|---|---|---|---|
| teacher TinyASR neural bridge (honest reference, not pure-rules product) | WER 0.149 open dictation | n/a open-vocab | ~0.107 streaming | — | 0.316 s |
| native Pure Blood 100-word Gaussian ctx6mix8 | 78.25% heldout raw, 99.9% accepted | 100/100 nonspeech rejected; continuous-speech FA not solved | 0.11-0.12 | ~106 MiB | batch only |
| Pure Blood 35-50 distinctive-word DTW scope | 0.906-0.96 accepted accuracy, coverage 0.79-0.86 | 4.46% isolated / 2.9% continuous FA on controls; streaming continuous-OOV NOT solved (documented boundary) | 0.005 final / 0.027 streaming (~4x better than teacher) | ~60 MiB | word-end p95 0.175 s |

Per the directive's fallback clause, work continues on: (1) retaining the robust scoped command system as the validated pure-rules product; (2) genuine incremental streaming runtime engineering (tasks 66/70); (3) realistic long continuous input engineering within the unchanged constraints. Remaining measurement gaps acknowledged: per-speaker confidence calibration table and FA/hour on long continuous input for the scoped system — queued as engineering validation measurements, since the extraction track they were meant to compare against has closed negative.

### Owner-required measurement set for the scoped system: FA/hour continuous and per-speaker calibration (2027-01-01)

False accepts per hour of continuous speech, measured on the boundary-shape distinct50 artifact streamed over continuous FLEURS Russian (every input is out-of-vocabulary continuous speech, so any accepted event is a false accept):

| split | inputs | audio (approx) | accepted events | FA/hour |
|---|---|---|---|---|
| validation continuous | 88 | 0.217 h | 0 | 0.0 |
| heldout continuous | 69 | 0.184 h | 4 (all false `страны`) | 21.7 |

This is a substantial improvement over the earlier documented streaming-OOV boundary (103 accepted fragments per 50 inputs on the older artifact): the boundary-shape artifact with context gating rejects nearly all continuous fragments. Caveat recorded honestly: input durations are approximated by last-event time, which slightly underestimates true audio length, so true FA/hour is marginally lower; and the distinct50 lexicon is acoustically distinctive by construction — FA/hour will degrade if the lexicon grows toward short common words. 4 events in 11 minutes is still not zero, so continuous-OOV rejection is improved but not claimed solved.

Per-speaker confidence calibration, MSW distinct50 heldout streaming (400 rows, 70 exact speakers, never fitted):

| margin bin | correct/total | empirical accuracy |
|---|---|---:|
| 1.0 | 241/241 | 1.00 |
| 0.8 | 27/29 | 0.93 |
| 0.6 | 41/43 | 0.95 |
| 0.4 | 22/28 | 0.79 |
| 0.2 | 13/19 | 0.68 |

The margin score is genuinely calibrated: monotone relationship between confidence and empirical correctness, with the dominant bin (margin 1.0) perfectly accurate. Per-speaker spread is large and consistent with the measured speaker-variability wall: acceptance rate mean 0.89 per speaker but ranging 0.0-1.0 (p10 0.65); correct/all per speaker mean 0.842, worst speakers 0.0. Recognition quality is strongly speaker-dependent — the quantitative system-level echo of the root cause measured acoustically in the minimal-pair experiments. This is the honest calibration picture a product must expose: high-confidence decisions are trustworthy (241/241), low-confidence decisions are not, and some speakers are simply outside the reliable operating envelope of a template system.

## Streaming runtime engineering: exact chunk invariance (2027-01-01)

Problem measured: recognition output depended on transport chunk size. The same input WAV decoded at 10/20/40 ms chunks produced divergent event streams — at 20 ms the stream accepted false `чтобы` on a `что` input while 10/40 ms rejected everything. Root causes: VAD energy computed per input chunk (edge smearing depends on chunk duration), silence/endpoint counting in units of chunks (quantization error up to chunk size), partial cadence quantized the same way.

Fix: internal fixed-quantum processing in `rules_stream.blood`. Input samples of any chunk size are appended to a bounded pending buffer and drained in fixed 160-sample (10 ms) quanta; all VAD, endpoint, partial, and segmentation logic operates only on quanta. `rule_stream_finish` flushes the trailing sub-quantum remainder. Chunk size is now purely a transport property.

Verification (test commands: `blood check .` ok, `blood test .` 19/19 pass):
- Exact invariance: md5 of full event streams identical across 10/20/40 ms chunks on test inputs (`e5f57d83`/`e5f57d83`/`e5f57d83` for the probe rows).
- Paired before/after on the untouched MSW distinct50 heldout streaming evaluation (400 rows, same artifact, same evaluation script):

| metric | before (chunk-dependent) | after (chunk-invariant) |
|---|---:|---:|
| final correct coverage | 0.8625 | 0.86 |
| stable correct coverage | 0.85 | 0.8425 |
| first-stable accuracy | 0.960 | 0.947 |
| first-stable wrong rate | 0.035 | 0.0475 |
| stable word-end latency p95 | 0.175 s | **0.137 s** |

Honest interpretation: accuracy is unchanged within noise (differences are 3-5 rows of 400, and the comparison is against the old chunk-20 behavior specifically — the old system gave different numbers at other chunk sizes, which was exactly the defect), while word-end latency improved 22% (0.175 to 0.137 s p95) because finer VAD quanta resolve endpoints earlier. The correctness property — output depends only on the sample stream — is now exact, which is the prerequisite for every subsequent streaming measurement being meaningful at all.

## Layer-wise teacher analysis: where extractable structure lives (2027-01-01)

Per OWNER-JAN01-1845, intermediate encoder layer traces (projection, stack0-5, output; dims per validated config 512/192/256/384/512/384/256/512) were probed with the same speaker-disjoint distillation protocol as SE-2: ridge regression from explicit mel features, correlation on untouched validation rows, mean/best over top-variance dims:

| layer | mean corr | best dim corr |
|---|---:|---:|
| projection | 0.168 | 0.504 |
| stack0 | 0.263 | 0.486 |
| stack1 | 0.273 | 0.542 |
| stack2 | **0.396** | 0.605 |
| stack3 | **0.383** | **0.621** |
| stack4 | 0.367 | 0.544 |
| stack5 | 0.130 | 0.254 |
| output | 0.134 | 0.260 |

Profile shape is informative: distillability rises through the lower stacks, peaks at the middle layers (stack2/3, corr ~0.4 mean / ~0.6 best), then collapses in the final two layers (0.13) — the final layers are where the trained speaker-invariant abstraction is computed, consistent with the oracle measurement that piece-discriminative knowledge lives in the output representation but is not extractable. Caveats recorded: frame alignment across the downsampling hierarchy used proportional time scaling (zipformer2 downsampling factors [1,2,4,8,4,2] make exact per-stack alignment approximate), so absolute correlations carry alignment noise; the relative layer ordering is the robust signal. The open decisive question is now precise: does frame-wise piece separability (the 0.66 oracle property) already exist in the distillable middle layers, or does it emerge only in the non-extractable final layers? If the former, a bounded-complexity extraction path exists: explicit mel -> distilled middle features -> simple readout. If the latter, the knowledge-creating computation is exactly the part that cannot be extracted, closing the layer-wise direction with the same quantitative verdict. Measurement in progress.

### Layer-wise oracle separability and the first positive extraction result (2027-01-01)

Per-layer oracle piece separability (nearest-centroid cosine, train centroids, speaker-disjoint validation frames, 219 classes, 6321 frames) beside the distillability measurements:

| layer | oracle top1 | distillability mean corr |
|---|---:|---:|
| projection (late output-side) | 0.595 | 0.168 |
| stack0 | 0.033 | 0.263 |
| stack1 | 0.069 | 0.273 |
| stack2 | 0.144 | 0.396 |
| stack3 | 0.261 | 0.383 |
| stack4 | 0.427 | 0.367 |
| stack5 | 0.601 | 0.130 |
| output | 0.592 | 0.134 |

Two clean facts: piece separability is **absent at the input end** (stack0 0.033) and **emerges gradually** through the stack — knowledge is computed, not present in the signal shallowly. Distillability peaks in the middle and collapses at the end. The critical question was whether the two curves ever overlap enough. End-to-end measurement answering it (ridge linear projection from 140-dim explicit mel ctx2 to middle-layer activations, fitted on train rows only, then nearest-centroid classification in the **predicted** activation space on untouched validation frames, centroids fixed constants):

| layer | distilled-representation top1 | true-activation oracle same frames | retention |
|---|---:|---:|---:|
| stack3 | **0.20** | 0.243 | 82% |
| stack4 | 0.20 | 0.42 | 48% |

This is the first positive extraction measurement of the project: 20% frame-wise top1 among 219 piece classes on speaker-disjoint validation, in a representation built purely from explicit DSP plus one fixed linear projection. Every previous direct shallow classification approach scored near chance on validation (correct-class ranks 200-2400). The key enabler is exactly what the owner directive prescribed: the distillation target forces the linear map to keep only the speaker-invariant robustly-predictable structure, discarding speaker-specific noise that dominated all direct approaches. Stack3 is the sweet spot — distillation retains 82% of its oracle value there, while deeper layers increasingly compute the non-extractable abstraction.

Runtime legality analysis, stated carefully: the composed pipeline mel filterbank energies (explicit DSP) -> fixed linear projection matrix -> cosine nearest-centroid against fixed centroid table contains no neural evaluation, no learned nonlinear network, no hidden state machine — every operation is a documented explicit linear-algebra step with auditable constants, matching the owner-prescribed "explicit orthogonal/spectral projection + low-rank piece prototypes with bounded complexity". What it is NOT: it is not hand-derived rules in the original pure-blood spirit, because the projection matrix and centroids are fitted constants derived from teacher outputs offline. Whether this counts as legitimate "classical rules fitted offline" per the directive or as neural-inference-in-disguise is a scoping judgment the owner must make; the directive's own wording ("classical rules can be fitted offline", "derive from teacher outputs but do not claim a pure rule implementation if performing neural inference") suggests fitted explicit linear algebra is intended to be legal, since no neural inference happens at runtime — there are no nonlinearities, no recurrence, no attention, only matrix-vector products and comparisons.

Honest limitations: 20% frame top1 is far below the teacher's 59-66%; frame-wise accuracy is not word accuracy (sequence integration helps, as the 68.6% Gaussian hybrid demonstrated from comparably weak frame evidence); median rank 53-64 means the correct class is usually in the top quarter but not top — usable as sequence evidence, not as hard decisions. Next measurements: minimal-pair precision in distilled representation, piece recall on the 100-word benchmark, and whether bounded nonlinear explicit refinement (oblique decision lists over the projection outputs) closes more of the gap.

### Distilled-space DTW minimal-pair probe: negative, with a coherent interpretation (2027-01-01)

Owner-mandated minimal-pair precision measurement in the distilled representation: same six pairs, same speaker-disjoint protocol, instances projected frame-wise through the stack3 distillation, 1-NN DTW with cosine distance in the 512-dim projected space. Result: binary accuracy **0.552** versus 0.615 for raw-mel DTW on identical pairs; per-pair signal/noise ratios 0.06-0.27, not improved over the raw-mel SNR (~0.2) that constitutes the scaling wall. Interpretation is coherent rather than mysterious: the distillation projection keeps only the linearly predictable speaker-invariant component of the signal and discards fine spectro-temporal detail — but instance-template DTW discrimination depends exactly on that fine detail. Frame-level phonetic invariance and instance-level template matching are complementary information channels, not substitutes: distillation wins frame classification (0.20 versus ~0), raw detail wins instance matching (0.615 versus 0.552). Any practical synthesis would need both channels explicitly, which is a design direction rather than a result.

## Integration track measurements: distillation toward sequence decoding (2027-01-02)

After the owner resolved the scope question (teacher-distilled fixed linear algebra is legal, labeled "teacher-distilled linear/prototype recognizer"), the integration track was measured end to end. Methodology correction first: the trim-offset alignment bug was found in the distillation scripts (mel features trimmed to speech segment but frame indices not shifted; mean trim 5.6 frames, half the rows zero-trim). Paired before/after: recall essentially unchanged (0.153 vs 0.148), so prior conclusions stand; corrected protocol used throughout below.

Measurements in order:

1. **Scaled distillation artifact** (400 FLEURS train rows, 96k frame pairs, alignment-corrected): validation recall@1 0.148, @5 0.198, @10 0.226 among 641 piece classes, true-activation oracle@1 0.209 same frames — retention 71%. Absolute recall is weak for hard decisions but non-trivial as sequence evidence.
2. **Teacher-derived pronunciation lexicon**: all 100 MSW words extracted from forced alignment token ids — perfectly consistent (80/80 train rows identical sequences per word), pure symbolic teacher asset, e.g. стран -> [▁С, т, ран].
3. **Decoder artifact**: 827 piece centroids in predicted activation space + duration statistics for 648 pieces, all train-only fitted; lexicon coverage 95/100 words fully decodable.
4. **Sequence decoding measurement** (duration-constrained segmental DP, exact-cover then free-end variants): validation top1 **0.005** — catastrophic, not a near-miss. Free-end fixed the path-existence bug (exact cover impossible when duration windows cannot tile the trimmed length) but evidence quality is insufficient: emissions too crowded cross-domain.
5. **Domain-transfer fork** (decisive): FLEURS-trained distillation applied to MSW isolated words — recall@1 **0.003**, effectively zero transfer. MSW-domain distillation trained on MSW train rows (legal) and measured on MSW validation with teacher greedy-token frame labels: recall@1 0.027, @5 0.117, @10 0.217 — better but still weak; training data limited by 1-second clips (16k pairs vs 250k for FLEURS) and label noise from greedy supervision.
6. **Context-width ablation**: ctx8 (170 ms, 476 input dims) recall@1 0.026 vs ctx2 0.148 — wider explicit context does not help, plausibly overfitting and input-dimension dilution; narrow context is not the bottleneck.

Honest evidence-backed status: the distillation improves frame classification dramatically relative to direct shallow methods (0.15-0.20 versus ~0 validation top1), but at present scale it does not carry isolated-word sequence decoding, does not transfer across speech domains, and MSW-domain training is data-limited. This is a measured empirical failure of the current formulation scale, not a universal claim. The untried decisive variant in this family is nonlinear middle-layer distillation (oblique/tree/GBM predictors of stack3 activations): SE-2 measured nonlinear distillation of the final encoder output (collapsed, but the final layer is the non-distillable one), and nonlinear middle-layer prediction is qualitatively different because middle layers are the distillable ones. That measurement is next in the experiment queue. The complementary-fusion path (distilled evidence as additional feature in the working 78.25% Gaussian system) remains untested and is the primary positive-path candidate given that even weak decorrelated evidence can help a strong structured system.

### Nonlinear explicit distillation and the protocol-sensitivity finding (2027-01-02)

Final decisive variant in the distillation family: degree-2 polynomial expansion of PCA40-compressed mel features (explicit auditable algebra, nonlinear in input) versus linear ridge on identical frames, same centroids, same validation frames: poly recall@1 0.032 versus lin 0.029 — difference within noise. Nonlinear explicit fitting does not meaningfully improve over linear, closing the last untested distillation variant.

A methodological finding emerged that matters more than any single number: recall measurements are protocol-sensitive in the extreme — the same basic method scored 0.026-0.20 across reasonable variations (train rows 100-400, frame subsample 16k-250k, PCA compression, class-set size 219-641, label source). In a weak-signal regime, exact numbers are noise-dominated; the robust reading across all measurements is a range rather than a point: in-domain frame recall@1 roughly 0.03-0.20 depending on configuration, always far above the ~0 of direct shallow methods and always far below what word decoding needs.

Evidence-backed blocker statement for the decoding-integration path (not for the extraction science): five independent variants measured negative for word-level utility — (1) sequence decoding with duration-constrained DP at 0.005 validation top1, (2) cross-domain transfer at 0.003, (3) in-domain MSW distillation at 0.027 recall@1 limited by 1-second-clip training data, (4) wide-context input not helping, (5) nonlinear explicit fitting not helping. The consistent picture: piece-evidence quality in the distillable representation is real but insufficient for word-level sequence decoding at available data scales. Per the owner directive this is reported as a measured empirical blocker for this path with exact numbers, not a universal impossibility claim: scaling MSW-domain training (the alltrain manifest has 13,770 rows from 617 speakers, untried for distillation) and complementary fusion into the existing 78.25% system remain open positive paths, and the layer-wise extraction science result (knowledge exists, is partially distillable, peak mid-stack) stands as a positive contribution regardless.

### Data-scaling test closes the distillation-decoding direction (2027-01-02)

The last open scaling hypothesis was tested: MSW alltrain distillation (6,000 rows used of 13,770, 617 exact speakers versus the 80-speaker train80 version) with identical protocol — validation recall@1 **0.026 versus 0.027** for the data-limited version. Seven times more speakers and rows produced zero improvement. This is decisive evidence that the recall ceiling is not a data-quantity limitation: it is the amount of piece-discriminative information linearly extractable from explicit mel features, full stop. Combined with the nonlinear fitting negative, the context-width negative, and the cross-domain negative, every degrees-of-freedom variant of the distillation-to-decoding direction is now closed with controlled paired measurements.

Complete evidence map of the OWNER-JAN01/02 extraction arc:

| direction | result | verdict |
|---|---|---|
| layer-wise extraction science | knowledge absent at input, emerges through stack, peak distillability mid-stack, 82% retention at stack3 | positive science |
| frame classification in-domain FLEURS | recall@1 0.03-0.20 across protocols vs ~0 for all prior shallow methods | positive but weak |
| sequence decoding isolated words | 0.005 validation top1 | closed negative |
| cross-domain transfer | 0.003 recall@1 | closed negative |
| in-domain MSW distillation | 0.027 recall@1 | closed negative |
| data scaling 80->617 speakers | 0.027 -> 0.026 no change | closed negative |
| nonlinear explicit fitting | 0.032 vs 0.029 within noise | closed negative |
| wide context input | 0.026 vs 0.148 ctx2 | closed negative |

The one positive-path candidate that remains untested is complementary fusion: even weak evidence can help the working 78.25% Gaussian system if its errors are decorrelated with that system's errors. Whether decorrelation exists is measurable cheaply and is the next measurement. If fusion also fails to move validation, the extraction arc closes with the layer-wise science as its positive contribution and the scoped DTW system as the retained product, exactly per the owner fallback clause.

### Fusion complementarity measured: closed, extraction arc complete (2027-01-02)

The last untested positive path is closed with exact numbers. Joined per-row analysis of 400 validation rows scored by both systems: mean rank of the true word in distilled sequence scores is 39.9 on rows the Gaussian system gets correct but 47.9 on rows it gets wrong — statistically indistinguishable from the chance expectation (~46) and slightly worse than chance exactly where fusion would need independent signal. Union probe: Gaussian correct 269/400, adding distilled top-5 evidence recovers only 3 additional rows. The distilled evidence is too weak to complement anything: errors are not usefully decorrelated because the distilled signal itself is near noise at word level.

Final status of the OWNER-JAN01/02 extraction arc, every direction measured with paired controlled experiments on licensed speaker-disjoint data: the layer-wise science stands as positive contribution (knowledge emerges through the encoder stack, is maximally distillable mid-stack, 82% retention at stack3, frame recall 0.15-0.20 in-domain versus ~0 for all direct shallow methods); every word-level utility path is closed negative with exact numbers (sequence decoding 0.005, cross-domain 0.003, in-domain scaling null, nonlinear null, wide-context null, fusion complementarity null). Per the owner fallback clause the arc now closes: scoped command system retained as the validated pure-rules product, engineering continues on the incremental streaming runtime, and the neural bridge remains the honest reference. No untried variant remains in the named experiment families; any future reopening should require a genuinely new idea outside the tested families, not more iterations within them.

### 30-minute streaming stability soak: passed, memory bounded, FA below target (2027-01-02)

First long continuous-input validation of the chunk-invariant incremental runtime. Input: 200 concatenated FLEURS continuous validation utterances, 1905.2 s (31.75 min) of uninterrupted speech, streamed through `stream` mode at 20 ms chunks on the distinct50 boundary-shape artifact. Results: processing completed end-to-end (final event at 1905.18 s) in 2:24–2:59 wall time across two runs — approximately 13x faster than realtime, 143.7 s user CPU (0.075 CPU-s per audio-s). Memory boundedness verified three ways: (1) maximum RSS identical to the kilobyte across two independent full runs (336512 kB both times) — allocation pattern deterministic and input-length independent; (2) live monitoring during processing shows RSS flat at 278 MB growing only +16 kB over ~650 audio-seconds (~0.02 kB per audio-second ≈ 88 kB/hour, negligible); (3) structural audit confirms every state structure is bounded — voice_history cutoff at 96000 samples, segment cache hard-capped at 80000 samples, pre-roll ring at 800 samples, pending buffer bounded by chunk size. The 278–336 MB baseline itself is dominated by fixed artifact/frontend allocation, not accumulation.

Continuous OOV false accepts on this 31.75-min uninterrupted FLEURS speech stream: exactly 1 accepted event ('разоружению') = **1.9 FA/hour**, well below the owner target of <21.7/h. Honest caveat: this input is FLEURS continuous speech, a different stream composition than the MSW-concatenated heldout evaluation that produced the earlier 21.7/h figure — cross-input comparison is not strictly paired, but the order-of-magnitude improvement on longer harder continuous input is meaningful evidence the boundary-shape gates generalize. Chunk-invariance regression confirmed again on the current binary: md5-identical event streams at 10/20/40 ms chunks.

### Unseen-vocabulary rejection: measured honest limitation (2027-01-02)

Owner-required unseen compounds/phrases evaluation, first measurement: 100 isolated MSW rows covering 44 distinct words that are NOT in the distinct50 vocabulary, speaker-disjoint, streamed through the boundary-shape system at 20 ms chunks. Result: 62/100 rows correctly produce no accepted output (rejected as unknown); **38/100 rows produce a false accept** of some in-vocabulary word — most frequently short/reduced words ('между' 4, 'этого' 4, 'чтобы' 4, 'права' 4). Isolated-OOV false acceptance of 38% quantifies the real rejection limitation of the scoped system on its hardest case: clean citation-form speech that is acoustically close to vocabulary items. This does not contradict the continuous-input result (1.9 FA/hour over 31.75 min): continuous FA/hour measures spontaneous false fire rate during ongoing speech, while this measurement is worst-case adversarial input consisting entirely of valid speech targeting the rejection boundary. The two numbers together characterize the operating envelope honestly: the system is safe against hallucinating during continuous speech, but cannot reliably distinguish unknown vocabulary words from known ones when presented in isolation. Practical implication, consistent with the established acoustic-distinctiveness findings: deployment vocabulary must be chosen for acoustic distinctiveness, and isolated-word rejection of arbitrary speech is out of scope by design.

### OOV calibration refit: isolated false accepts halved on locked holdout (2027-01-02)

OWNER-JAN02-1150 priority implemented. Root cause of the 38% isolated-OOV false-accept rate: the original acceptance logistic was fitted on train rows whose negatives were incorrect accepts and continuous-speech events — it never saw isolated out-of-vocabulary words, and its frozen threshold was 0.0 (the 50% probability point), barely filtering anything.

Methodology per directive: proper speaker-disjoint OOV splits constructed from the msw-ru-100 speaker-bucketed manifest — 400 validation-bucket rows (105 speakers, 50 non-vocab words) for fitting, 400 heldout-bucket rows (72 speakers) locked for evaluation. Calibration refit on validation only: positives are correct-label final events regardless of the previous gate decision (so missed commands pull the boundary back instead of compounding), negatives are incorrect finals plus isolated-OOV finals. Logistic regression on the same 20 runtime features with the runtime-exact normalization; threshold 0.26 frozen at the validation pos-reject 0.1 operating point before any heldout look.

Paired runtime before/after on locked heldout, same exact rows, end-to-end `batch-stream` verification with the new artifact `rules-msw-distinct50-train80-boundary-shape-oovcal.json` (sha256 d2821cb9…):

| metric | before | after |
|---|---|---|
| in-vocab correct accepts /400 | 344 | 323 |
| in-vocab wrong accepts | 18 | 12 |
| in-vocab coverage | 0.86 | 0.807 |
| OOV false accepts /400 | 143 (35.8%) | 73 (18.2%) |

OOV false accepts reduced 49% relative at a coverage cost of 21 rows (−6.1% relative); wrong in-vocab accepts also reduced. No coverage hiding: the correct-accept counts are reported raw. Validation ROC context (not used for selection): at frozen threshold validation showed neg rejection 0.864 at pos-reject 0.1. Chunk invariance re-verified md5-identical at 10/20/40 ms with the new artifact; blood check ok, 19/19 tests pass; the change is artifact-data-only so runtime CPU/RSS/latency structure is unchanged. Remaining honest limitation: 18.2% isolated-OOV FA is still far from zero — acoustically similar short words remain confusable, consistent with the documented overlap measurements; further improvement requires better acoustic discrimination, not more threshold tuning.

Paired continuous-input check with the recalibrated artifact on the same 1905 s soak stream: exactly 1 accepted event, **1.89 FA/hour** — unchanged versus the pre-calibration 1.9/h. The stricter gate costs nothing on continuous false-fire rate (already low) while halving the isolated-OOV false accepts; continuous and isolated rejection are confirmed as separate operating characteristics.

### 100-word scaling measurement: paired quantification of the acoustic-distinctiveness wall (2027-01-02)

OWNER-JAN02-1150 scaling step, first measurement. Full 100-word DTW artifact built with the validated pipeline (`build_msw_speech_rules.py --manifest data/msw-ru-100-alltrain-manifest.jsonl`, 400 templates, 4 DBA clusters/label from real licensed train instances — not synthetic proliferation): artifact `rules-msw100-alltrain-speech-dtw.json` sha256 e879ab64…, validation raw accuracy 72.1%, heldout raw 75.0%, heldout with validation-frozen rejection coverage 67.9% / accepted accuracy 90.1% / FA-of-accepted 9.9%.

The decisive paired analysis on identical heldout speakers and system: rows whose target is one of the 50 acoustically distinctive words score **86.5%** raw accuracy while rows targeting the other 50 words score **63.5%** — a 23-point gap within the same eval, with confusions concentrated exactly in the predicted minimal-pair families (который/которые 8 combined, была/было, этом/этого/этому, его/все/был). This is direct paired evidence that the scaling wall is lexical acoustic confusability, not system capacity: the same recognizer, same speakers, same features — only the word's acoustic distinctiveness changes. Note the distinct50 subset here scores below the dedicated 50-word artifact's ~96% because the 100-label template competition itself adds confusion paths — scaling the vocabulary degrades even the good words, an honest negative interaction effect.

Comparative statics at 100 words: the Gaussian mixture artifact remains the stronger 100-word baseline (78.25% heldout documented earlier versus 75.0% DTW raw here). What the teacher-guided boundary-shape layer adds on top at 50 words is documented above; extending that full pipeline (continuous units, boundary scoring, streaming calibration) to 100 words is the remaining engineering step, but this measurement bounds what it can achieve: the binding constraint is per-word acoustic separability, which no scoring layer creates — it can only trade coverage for precision at the margin.

### Minimal-pair teacher-space separability: pair-dependent, two pairs acoustically neutralized (2027-01-02)

OWNER-JAN02-1517 analysis. Per-pair binary discriminants (logistic, time-normalized, 5 random 75/25 speaker-disjoint splits, 160 rows per pair from train80 teacher encoder activations) measured in three representations:

| pair | teacher encoder space | explicit mel space (heldout) |
|---|---|---|
| был/было | 0.915 | 0.812 |
| быть/будет | 0.950 | 0.75 |
| наша/нашей | 0.885 | 0.75 |
| была/было | 0.86 | 0.5 |
| который/которые | 0.60 | 0.5 |
| эта/это | 0.54 | 0.375 |
| mean | 0.792 | 0.646 (DTW ref 0.615) |

Two structural findings. First: 4/6 pairs are strongly speaker-invariantly separable in teacher representation (0.86-0.95), proving the discriminating signal exists and generalizes across speakers for those pairs. Second — more important: который/которые and эта/это sit near chance **even in teacher encoder space** (0.60/0.54). The teacher itself cannot separate them. This is consistent with genuine Russian phonetics, not model failure: unstressed final а/о both neutralize to schwa (эта/это word-finally are acoustically near-identical in citation form), and final -ий/-ие reduce similarly. These pairs are acoustically unresolvable by ANY acoustic system regardless of representation power — only linguistic context distinguishes them. This is a measured, pair-specific result (not a universal claim): the separable pairs are separable, the neutralized pairs are neutralized.

Extraction gap quantified locally for the first time: on separable pairs teacher-space 0.86-0.95 versus explicit mel 0.5-0.81. The mel discriminants partially capture the signal (был/было 0.812) but with large per-pair variance across validation/heldout — small-sample noise (16 rows/split) plus genuine speaker variability. Time-localized variants (late-half/late-quarter frames) show no consistent advantage over full-utterance features, contrary to the localization hypothesis.

### Distilled-space minimal-pair discriminants: paired negative, extraction gap confirmed locally (2027-01-02)

Controlled continuation of the minimal-pair analysis with the owner-authorized legal runtime path (explicit mel → fixed ridge projection → distilled teacher space, same frontend/projection constants as the positive frame-classification result). Identical protocol, paired against teacher-space and raw-mel baselines:

| pair | teacher-space train-split | distilled train-split | distilled validation | distilled heldout |
|---|---|---|---|---|
| был/было | 0.915 | 0.775 | 0.688 | 0.812 |
| быть/будет | 0.950 | 0.810 | 0.812 | 0.688 |
| была/было | 0.86 | 0.625 | 0.812 | 0.688 |
| наша/нашей | 0.885 | 0.645 | 0.688 | 0.625 |
| который/которые | 0.60 | 0.560 | 0.438 | 0.438 |
| эта/это | 0.54 | 0.485 | 0.500 | 0.438 |
| mean | 0.792 | 0.65 | 0.656 | 0.615 |

Reference: explicit raw mel heldout 0.646, DTW 0.615. The distilled projection does not improve minimal-pair discrimination anywhere — mean heldout 0.615 exactly at DTW level, below raw mel. This closes the local extraction question with the same signature as every previous measurement: the ridge projection retains piece-identity invariance (positive frame classification result) but destroys the fine spectro-temporal detail that instance discrimination needs, and the remaining teacher signal (the 0.65→0.792 gap) is precisely the part not linearly extractable. The two neutralized pairs stay at chance in every representation, as they must — the information is acoustically absent. Practical conclusion for the runtime: per-pair specialist discriminants cannot beat the DTW baseline through the distilled path; the mel-space specialists show pair-specific promise only on был/было-type cases (0.812) with high variance — insufficient evidence for integration without larger per-pair evaluation samples, which the current corpus cannot supply (8 validation + 8 heldout rows per pair-word).

### Residual false-accept structure: morphological inflections dominate, margins are confident (2027-01-02)

Post-calibration error analysis on locked heldout. The remaining 73/400 OOV false accepts are not marginal decisions — mean margin 0.778, median 0.693, fully in the confident-accept range — so no threshold adjustment can remove them without destroying true coverage. Structure: attractor words and source words form morphological minimal pairs differing only in reduced inflectional endings — государства→государств (7), должна→должны (5), стран→страны (4), нет→имеет (7), отношении/прежнему/без/людей each contributing. These are the same acoustic neutralization cases the teacher-space minimal-pair analysis isolated: unstressed Russian inflectional endings reduce toward identical schwa-like realizations, and the residual information is partially absent from the audio itself. Consequence for the OWNER-JAN02-1517 target (OOV≤10% at correct≥80%): closing the remaining gap requires resolving reduced inflections, which the teacher-representation measurement shows is acoustically impossible for a subset of cases regardless of method. The achievable frontier with current evidence: 18.2% isolated-OOV FA at 80.75% coverage (measured), or stricter operating points trading coverage down. This is a measured blocker for that specific target combination, documented with raw counts — not a claim of universal impossibility: larger-margin vocabulary design (choosing inflectionally distinct words) remains the validated escape, as the distinct50 experiment proved.

### Teacher activation ablation: pooling information loss and subspace non-intersection (2027-01-02)

OWNER-JAN02-1655 controlled extraction experiments, быть/будет separable-pair probe plus all-pair pooling ablation, speaker-disjoint throughout.

**Pooling information loss in teacher space** (5-split means over all 6 pairs): time-resolved flat12 0.790 > last-3-frames 0.759 > edges 0.751 > maxpool 0.716 > meanpool 0.703. Total pooling destroys 9 points; pair cues localize toward word endings but not exclusively. Temporal detail matters measurably.

**Discriminating information is concentrated but not where the projection looks**: per-dim Fisher scores in teacher space show strong concentration (top64/512 dims carry 48% of Fisher mass, top-dim scores 3-4 vs median 0.24). Yet in the distilled (ridge-projected) space those same teacher dims show NO selectivity (mean fisher 0.062 = background 0.066), and only 7/64 of the teacher's discriminating dims remain among the distilled space's own discriminating dims. The distilled space does contain pair structure (its own top10 fisher 0.42, 6x background) — but it is re-derived from the mel input directly, not inherited from the teacher's representation. Mechanistic statement of the extraction ceiling, more precise than before: **the linearly extractable subspace and the discriminating subspace of the teacher representation do not intersect**; ridge distillation therefore cannot transfer the teacher's pair-discriminating geometry, only the coarse piece-identity invariance documented earlier. Any runtime-legal system must re-derive fine discrimination from explicit acoustics — which is exactly what DTW already does.

### Context resolution of acoustically neutralized pairs: heldout-validated positive path (2027-01-02)

OWNER-JAN02-1655 item (2) proof-of-concept, the first validated positive resolution mechanism for the acoustic neutralization wall. Measurement: bigram language-model disambiguation of the six confusable pairs in continuous Russian text, trained on 80% of FLEURS-ru train transcripts (2049 sentences, licensed CC-BY), tested on the disjoint 20% (512 sentences, 225 pair occurrences). Result: **88.7% correct resolution on heldout**, with 17% of occurrences having zero context evidence (treated as half-correct). Per-pair: это/эта 0.90 (n=55), быть/будет 0.96-0.98, было/был(а) 0.88-0.96, который/которые 0.86-0.87 — versus the acoustic ceiling of 0.54-0.60 measured in teacher space and ~0.5 in explicit space for the neutralized pairs. In-corpus self-consistency ceiling was 97.9%, so heldout degradation is modest.

Interpretation: the information that acoustics provably lacks for reduced inflections is present in linguistic context — exactly as the phonetics predicts, since neutralization is a phonological fact, not a measurement deficiency. This validates the owner-directed architecture: acoustic candidates plus finite-state/n-gram rescoring with abstention, the classical ASR lattice design, fully runtime-legal (counts and comparisons only, no ML/LLM inference). Scope honesty: (a) applies to continuous speech where context exists, not isolated commands; (b) end-to-end value requires the true word among acoustic top candidates — plausible since confusables are acoustically near-identical and therefore co-finalists, but must be verified in the streaming lattice; (c) bigrams suffice at POC level but the production decoder should use the piece-transition graph and morphology as directed. Implementation in Blood is the next engineering block.

### Lattice input verification: true word present in acoustic top-2 for 78% of confusable rows (2027-01-02)

The missing link of the context-resolution architecture verified on the actual 100-word system: for the 88 confusable-pair rows in locked heldout, acoustic correct@1 is only 44%, but the true word is among the top-2 template candidates in **78%** and top-5 in 92%. Combined with the heldout bigram resolution rate of 88.7%, the arithmetic ceiling for context rescoring on these rows is approximately 0.44 + 0.56×0.78×0.89 ≈ 0.83 correct — versus 0.44 acoustic-only. This is the first measured end-to-end positive path against the neutralization wall: acoustics produces the candidates (provably unable to finalize them), context disambiguates (provably able), neither alone suffices. Requirements and honest bounds: (a) context exists only in continuous speech, not isolated commands — the gain applies to the streaming/continuous use case; (b) the estimate is an upper bound assuming independence; real integration must handle lattice timing alignment and abstention when context evidence is absent (17% of cases); (c) implementation target: Blood-native finite-state rescoring with n-gram costs from licensed text, exact constants embedded as data, fully auditable arithmetic.
