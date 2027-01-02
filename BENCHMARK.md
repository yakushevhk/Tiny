# Benchmarks

Status: reproducible bridge-level baseline on a legal synthetic speech corpus. These are not release-quality claims, not natural-human-speech claims, and not comparisons against other ASR systems.

## Fixed upstream/runtime pins

- TinyASR upstream commit: `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`
- Runtime model: `en-ru-uk.tzf`, SHA256 `78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69`
- VAD: `silero_vad.onnx`, SHA256 `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31`
- tinypar: `tinypar.tpar`, SHA256 `0a1d94dd4580a67ba3a38946ff66681e2640bf02e411604410a12b6103896ac9`
- Model weights: unchanged; no training, fine-tuning, QAT, quantization, or repacking
- Bridge inference threads: 4

## Host and tools for the initial 720-row dev runs

- Linux x86_64 VM, kernel `6.8.0-1060-aws`
- CPU reported by `/proc/cpuinfo`: `Intel(R) Xeon(R) Processor`, 8 logical CPUs exposed to the VM
- Rust `1.100.0`; ffmpeg `4.4.2-0ubuntu0.22.04.1`; Blood `0.0.26`
- Date: 2026-12-29
- Exact raw outputs: `benchmark/results/*.jsonl` and `*-summary.json`

## Runtime optimization round

The current low-CPU streaming, thread-pool rejection, multi-minute file/live evidence, and opt-in dictionary dev/heldout paired tables are in `RUNTIME_OPT.md` with raw artifacts under `research/runtime-opt/`.

## Synthetic corpus

Default generator output used here: 900 rows total, 720 dev rows measured below. Rows cover RU/EN/UK, digits, money, dates, names, acronyms/brands, code-switch, fillers, pauses, short/long utterances, and variants clean 16 kHz mono, 32 kbps Opus, deterministic white noise, and 44.1 kHz stereo. Manifest SHA256 for the generated local corpus: `b095bb7f3a3163ede516328e52614de83e4f8af5f5d4233923fb86151353005d`.

TTS is synthetic Piper speech, not human speech. Licenses and regeneration commands are in `benchmark/README.md`. Every fifth base utterance is held out; held-out rows were not used for beam/EOU iteration.

Primary normalization: lowercase, `ё→е`, punctuation stripped. A punctuation-aware secondary metric is also written. Raw digit accuracy intentionally compares digit substrings exactly, so number-word versus digit formatting differences remain visible instead of being normalized away.

## Dev-split results, beam comparison

| configuration | rows | WER | CER | punct-aware WER | exact digit accuracy | RTF p50 | RTF p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| beam 1 | 720 | 0.177744 | 0.144539 | see raw summary | 0.7852 | 41.94x | 93.27x |
| beam 4 baseline | 720 | 0.168631 | 0.136107 | 0.165273 | 0.7923 | 36.52x | 66.56x |
| beam 8 | 720 | 0.167514 | 0.135835 | see raw summary | 0.7946 | 28.51x | 46.80x |

Paired bootstrap, candidate WER minus beam-4 baseline WER:

| candidate | mean delta | 95% CI | decision |
|---|---:|---:|---|
| beam 1 | +0.009112 | [+0.003827, +0.014712] | rejected: significantly worse |
| beam 8 | -0.001117 | [-0.003266, +0.000805] | not adopted: no significant quality gain, materially slower |

Beam 4 remains the default.

## EOU pause-start experiment

The reverse-engineering experiment `(ws.len(), if eou { b.saturating_sub(12) } else { b }, 0)` was applied alone and measured on the same dev rows, then rolled back.

| configuration | WER | CER | exact digit accuracy | RTF p50 |
|---|---:|---:|---:|---:|
| beam 4 baseline | 0.168631 | 0.136107 | 0.7923 | 36.52x |
| EOU pause-start experiment | 0.171082 | 0.137742 | 0.7899 | 33.03x |

Paired candidate-minus-baseline WER delta: `+0.002450`, 95% CI `[+0.000588, +0.004408]`; positive here means worse. The patch did improve some date buckets, but regressed several Opus/name/pause/code buckets and overall WER. It is therefore rejected in this project state. Alignment-based first/last deletion counts postprocessed from raw rows are 56/0 baseline and 57/0 with the experiment after correcting the percent inverse-text-normalization false positive, so the synthetic corpus does not confirm a first/last-word deletion improvement.

The earlier reverse-pack numbers (`synthetic WER 6.73→5.80`, `FLEURS100 5.33→5.11`) remain preliminary small-sample diagnostics and are not used as claims here.



## Final dev validation after adopted context patches

The adopted hotword/context patches should be unreachable for these rows because the benchmark sends no hotwords. The full dev split was nevertheless rerun after adoption.

| rows | WER | CER | exact digit accuracy | alignment first/last deletion rows | duplicate pairs | timestamp violations | RTF p50/p95 | bridge peak RSS / peak threads |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 720 | 0.168939 | 0.136457 | 0.7876 | 50 / 0 | 0 | 0 | 12.48x / 28.71x | 104,572 KiB / 6 |

Paired final-minus-original-baseline WER delta: `+0.000307`, 95% CI `[-0.000886,+0.001582]`; this is not a statistically significant quality regression. RTF differences across benchmark runs are host-load dependent and are not used as a speed claim.

Raw output: `benchmark/results/dev-beam4-final-results.jsonl`, `dev-beam4-final-summary.json`, and `compare-final-vs-baseline.json`.


## Iteration: one-second initial polling lookahead

A pinned reproducer showed that polling upstream `Transcription::next()` after each small decode chunk could lose a very short initial word. The bridge keeps streaming input but delays the first iterator pull until 16,000 samples (1 s) have been fed. This is a bounded host-side pipeline change, not an upstream source patch or model change.

Dev comparison against the pre-fix final beam-4 run:

| rows | WER before | WER after | candidate-minus-before delta | 95% CI | CER after | exact digit accuracy after | alignment first/last deletion rows after | duplicate pairs | timestamp violations |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 720 | 0.168939 | 0.156290 | -0.012649 | [-0.017729,-0.007892] | 0.127918 | 0.8063 | 0 / 0 | 0 | 0 |

This eliminates the measured first-word deletion bucket on the synthetic dev corpus (50 rows → 0) and significantly lowers WER. The earlier “64 last-word deletions” were not audio loss: every case was the percent inverse-text-normalization mismatch (`2 процентов` reference vs `2%` hypothesis). First/last alignment now normalizes percent sign/word forms; primary WER still penalizes formatting differences.

Raw output: `benchmark/results/dev-beam4-firstpoll-results.jsonl`, `dev-beam4-firstpoll-summary.json`, and `compare-firstpoll-vs-final.json`.

## Fixed held-out result, final beam-4 pipeline

Held-out rows were reserved during generator construction and were not used for beam/EOU iteration. The final beam-4 pipeline was then run once on all 180 held-out rows. The reviewed hotword/context patches documented in `docs/UPSTREAM_PATCHES.md` do not execute for these rows because the benchmark sends no hotwords.

| rows | WER | CER | exact digit accuracy | alignment first/last deletion rows | duplicate pairs | timestamp violations | RTF p50/p95 | bridge peak RSS / peak threads |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 180 | 0.141217 | 0.082781 | 0.8056 | 1 / 0 | 0 | 0 | 11.84x / 20.12x | 96,304 KiB / 6 |

By language: EN WER 0.036012 (n=60), RU WER 0.165556 (n=60), UK WER 0.222083 (n=60). These are synthetic Piper voices; Ukrainian is the weakest bucket in this corpus and should not be generalized to natural speech.

Raw output: `benchmark/results/heldout-beam4-firstpoll-results.jsonl` and `heldout-beam4-firstpoll-summary.json`. The earlier pre-first-poll artifacts remain available as `heldout-beam4-final-*` for comparison, but the table is the current pipeline.



## Injected-live latency/partial stability, not a microphone measurement

Harness: `scripts/benchmark_live_injected.py`, 36 synthetic dev rows (12 per language) through the test-only `inject:` device. Input is file audio paced by the harness and is explicitly labelled `simulated_input`; these numbers measure pipeline behavior in this VM, not microphone permission/capture latency or real-time user-perceived latency.

| rows | time to first nonempty partial p50/p95 | time to final p50/p95 | mean partial events/row | mean partial-edit proxy | replace events | rows with overflow |
|---:|---:|---:|---:|---:|---:|---:|
| 36 | 0.443s / 1.584s | 2.490s / 6.491s | 11.75 | 2.768 word edits | 0 | 0 |

By language, TTFP p50 was EN 0.344s, RU 0.543s, UK 0.509s. Rows are evenly spaced across utterance scripts and cycle clean/opus/noise/rate variants. Raw output: `benchmark/results/live-injected-dev-results.jsonl` and `live-injected-dev-summary.json`.

## Natural FLEURS validation, fixed beam-4 pipeline

Dataset: complete public `google/fleurs` validation split for `en_us`, `ru_ru`, and `uk_ua`, downloaded locally with `scripts/download_fleurs.py` (CC-BY-SA-4.0; audio not vendored). Rows are marked held-out and were not used for beam/EOU/pipeline tuning. Normalization is the same benchmark normalization as the synthetic corpus, so these numbers must not be compared with differently normalized upstream reports.

| rows | WER | CER | punctuation-aware WER | exact digit accuracy | alignment first/last deletion rows | empty hypotheses | duplicate pairs | timestamp violations | RTF p50/p95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1075 | 0.077770 | 0.030389 | 0.077488 | 0.8377 | 17 / 0 | 1 | 0 | 0 | 38.73x / 64.59x |

By language: EN WER 0.092734 (n=394), RU WER 0.059917 (n=356), UK WER 0.079184 (n=325). Bridge end/peak RSS was 125,184/145,144 KiB across the 1075-row sequential run; because the sampler starts before model load, `rss_delta` is not a leak measurement. Natural-audio first-word deletion is reduced but not eliminated (17 rows), so it remains an open quality bucket. The one empty Ukrainian row (`uk-0291-1601`) is extremely quiet (about -48 dBFS peak); an external 42 dB amplification diagnostic recovered most words, confirming input amplitude/VAD sensitivity. Automatic gain was not adopted in this iteration because doing so from the held-out failure would violate the no-tuning-on-heldout rule and because indiscriminate gain can amplify noise/hallucinations; it is documented as an open pipeline problem for a dev-corpus experiment.

The regenerated taxonomy artifact agrees with the summary exactly: 17 first-missing rows, 0 last-missing rows, 1 empty hypothesis, 0 duplicate rows, and 0 timestamp violations. Worst-row raw examples are dominated by rare names/loanwords, very quiet input, or long-segment loss; they are diagnostic examples, not representative rows.

Raw output: `benchmark/results/fleurs-validation-beam4-results.jsonl`, `fleurs-validation-beam4-summary.json`, and `fleurs-validation-error-taxonomy.json` (regenerate with `scripts/error_taxonomy.py`).

## Long-form bounded-memory check

Generated input: the tiny synthetic Piper RU fixture repeated continuously to approximately 30 minutes of 32 kbps Opus audio. It is a stress input, not a meaningful WER corpus; the single reference intentionally does not match the repeated hypothesis, so WER is meaningless and omitted.

| workload | audio processed | elapsed | RTF | bridge RSS end | bridge RSS peak | threads end/peak | errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| one 30 min file | 1805.6 s | 33.889 s | 53.28x | 82,488 KiB | 95,296 KiB | 4 / 6 | 0 |
| same file twice sequentially in one bridge process | ~3611 s | 89.790 s total | 43.46x mean row | 83,848 KiB | 99,480 KiB | 4 / 6 | 0 |

End RSS differs from peak by allocator/model-cache behavior; the important result is no runaway growth across approximately 60 minutes of audio in one process. Raw output: `benchmark/results/long30-*.json` and `long60-two-pass-*.json`.

## Realtime wall-clock desktop+bridge soak

A 30-minute realtime-paced injected input (`injectrt:/tmp/tiny-long-30min.opus`, explicitly not a microphone) was run through the real Blood desktop application. The measured process tree is the Blood UI, `tiny-bridge`, and the controlled ffmpeg fallback decoder. Input completion reported by the app was `1805.0 s` audio in `1808.9 s` wall clock (`1.0x` realtime). The monitor continued for about two additional minutes after input EOF and showed terminal-state idle CPU of 0%.

|| measurement |
|---|---:|
| active process-tree CPU p50 / p95 | 119.46% / 150.04% of one logical core |
| all-samples process-tree CPU p50 / p95 | 118.47% / 148.98% |
| peak RSS | 296,892 KiB |
| RSS near 60 s / near 1800 s | 275,900 / 285,984 KiB |
| RSS after input EOF and ffmpeg exit | 241,312 KiB |
| peak threads | 53 |
| overflow/backpressure signals | none visible in the UI during the run |

The UI part of this measurement uses Mesa llvmpipe software rendering in the VM, so CPU is not representative of a hardware GPU backend. RSS grew by about 10 MiB across the 30-minute active window and then fell after ffmpeg exited; this is stable rather than runaway growth, though allocator/cache behavior means the small increase is not proof of a leak or of zero leakage. Raw samples: `benchmark/results/desktop-soak-realtime30-results.json`; derived summary: `desktop-soak-realtime30-summary.json`.

A preceding 12.35-minute diagnostic exposed a real UI resource bug: fixed 20 Hz child-output polling kept redraw active and the process tree measured CPU p50/p95 of 286.58%/361.83%. The final app polls at 50 ms only during initial responsiveness, 200 ms in steady active operation, and stops polling after terminal job state. Measured idle CPU after input EOF was 0%. Because official `IoChild` does not expose stdout fd registration for `ui.app.Shell.fd`, fully event-driven child output remains an upstream API gap documented in `docs/BLOOD_BLOCKERS.md`. Prefix diagnostic summary: `desktop-soak-prefix-before-ui-polling-fix.json`.

Bridge-level latency was measured separately in the realtime injected benchmark above. User-perceived desktop visual latency is not independently instrumented with a cross-process clock; the current UI polling bound is up to roughly 50 ms during the initial responsive window and up to roughly 200 ms in steady active operation, in addition to bridge latency.

### Current-head continuous-speech CPU spot check

At the polish head, a separate 3-minute realtime injected run used a dense continuous synthetic digit stream and the completed UI observed `180.5 s` audio in `180.7 s` wall clock (`1.0x` realtime). The compact status window was open. This is a short current-head spot check, not a replacement for the 30-minute soak above and not microphone evidence.

| configuration | active window | process-tree CPU p50/p95 | peak RSS | peak threads | terminal cleanup |
|---|---:|---:|---:|---:|---|
| compact panel open | 176 samples over seconds 5-185 | 138.97% / 201.49% | 327,264 KiB | 54 | Ctrl+Q exited UI and bridge; no processes remained |
| no compact panel, first-minute comparison | 59 samples over seconds 5-65 | 141.60% / 198.15% | 288,324 KiB | 53 | intentionally stopped while active |

The no-panel first-minute comparison is shorter and was terminated before EOF, so it is not a controlled benchmark of panel cost; it only shows that the compact panel is not the dominant cost in this dense-speech software-rendered run. CPU percentages are fractions of one logical core on the 8-logical-CPU VM. Raw artifacts: `desktop-soak-realtime3-panel-*` and `desktop-soak-realtime1-nopanel-*`.

## Stress findings already fixed

1. Opus-in-Ogg was whitelisted but Symphonia 0.6 has no Opus decoder. A controlled ffmpeg subprocess fallback now streams PCM without shell interpolation, with stdin closed, local-file protocol restriction, byte caps, cancellation propagation, and bounded runtime. Before the fix all Opus rows errored; after it the eight-row sample matched clean-row WER.
2. Cancellation during ffmpeg fallback decode returned a wrapped error and no terminal `done` event. Cancellation is now preserved as a terminal cancelled result. `scripts/bridge_stress.py` passes 16/16 checks: silence and white noise produce zero words; garbage/unknown/truncated files error clearly; corrupt model hash is rejected; queued cancellation works and the other job survives; repeated file sessions complete; an unrelated hotword boost is not hallucinated; virtual capture backpressure and injected pause/resume semantics pass. Raw output: `benchmark/results/bridge-stress-final.json`.
3. Streaming file decode/inference now feeds upstream `tinyasr::Transcription` incrementally instead of materializing decoded audio and pushing it in one call. This is required for bounded long-form memory behavior; exact 30-minute measurements are recorded below when present.

## Independent edge-quality corpus and final pipeline choice

A second synthetic corpus was generated after the first held-out split was closed. It has 576 rows: 432 dev rows used for candidate selection and 144 independent held-out rows used once after the final choice. Corrected manifest SHA256: `b7d7ee34355e5711595c6c6afa20fe5554c3f54a43781788f5abb4dff1809804`. Rows cover quiet gain-reduced speech at `-24/-36/-48 dB` (explicitly **not** labelled whisper), fast conversational speech, connected speech, tongue twisters, quiet onset, pauses/breaths, synthetic nonmusical white noise, code-switch, numbers/money, and hotword entities. No licensed native whisper corpus was available locally, so no whisper claim is made.

### File-mode dev comparison, clean-host rerun

The first fixed-threshold speed measurements were invalidated by two orphaned bridge processes consuming CPU/RSS on the host. They were killed and the baseline/candidate runs below were repeated on the clean host. Quality rows are deterministic; speed rows are still host-specific.

| configuration | rows | WER | CER | punct-aware WER | exact digit accuracy | first/last deletion rows | empty | RTF p50/p95 | bridge peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| upstream VAD `0.5/0.35` baseline | 432 | 0.138578 | 0.076368 | 0.135106 | 0.780864 | 1 / 0 | 0 | 40.95x / 73.90x | 99,728 KiB |
| fixed VAD `0.08/0.04` | 432 | 0.133273 | 0.073293 | 0.129801 | 0.787037 | 0 / 0 | 0 | 39.83x / 49.30x | 99,880 KiB |

Paired fixed-minus-baseline WER delta: `-0.005305`, 95% CI `[-0.009385,-0.001451]`; 24 rows better, 8 worse, 400 same. Fixed thresholds are runtime pipeline settings only; model weights are unchanged. Separate three-second digital-silence and white-noise probes still produced zero committed words.

An amplitude-gated dynamic variant reached WER `0.133505` and also had zero first/last deletions, but it produced one severe clean fast-digit segmentation regression not seen with fixed `0.08/0.04`; in realtime injected-live rows its output was exactly identical to fixed `0.08/0.04`. The dynamic implementation therefore remains opt-in experimental code and is not the application default.

A VAD-gated bounded gain experiment was rejected: WER `0.140219` versus baseline `0.138578` (paired delta `+0.001641`, CI crossing zero), with 37 rows worse versus 23 better and fast-speech regressions. It fixed one quiet-onset row but can clamp peaks and is not enabled by default.

### File-vs-live quiet-onset check

Nine matched rows (EN/RU/UK × clean/`-24 dB`/`-48 dB`) were compared through file mode and realtime-paced injected live input. File baseline lost the initial words in the Ukrainian `-48 dB` row; fixed VAD did not. Live baseline already had zero first-word deletions even without file-mode initial polling, so the one-second lookahead remains file-mode-specific rather than a live latency cost.

| path | quiet subset mean WER | first/last deletion rows | TTFP p50 | mean final-after-input latency |
|---|---:|---:|---:|---:|
| live baseline | 0.041667 | 0 / 0 | 0.829 s | 0.184 s |
| live fixed VAD `0.08/0.04` | 0.041667 | 0 / 0 | 0.829 s | 0.133 s |
| file baseline | 0.0972 | 1 / 0 | n/a | n/a |
| file fixed VAD `0.08/0.04` | 0.0417 | 0 / 0 | n/a | n/a |

### Realtime injected-live latency, not a microphone measurement

The wider 36-row realtime-paced `injectrt:` comparison produced no queue overflows. Baseline TTFP p50/p95 was `0.802/1.130 s`; fixed VAD was `0.756/1.163 s`. Final wall-clock p50/p95 was `4.755/8.369 s` baseline versus `4.796/8.317 s` fixed. Paired candidate-minus-baseline mean differences were `+0.012 s` TTFP (95% CI `[-0.042,+0.064]`) and `+0.014 s` final-after-input (95% CI `[-0.011,+0.038]`): no statistically demonstrated latency sacrifice. Fixed-VAD live subset WER was `0.085852`, first/last deletion `0/0`; the baseline run used the older harness before quality reconstruction was added, so its live WER is not compared here.

### Explicit hotword score evaluation

A 216-row dev subset paired 54 hotword rows with 162 connected/digits/code-switch control rows. All runs used fixed VAD `0.08/0.04` and explicit hotwords `Ася Морозова,Nokia,WiFi,FIC West,Amber Vale`.

| context score | subset WER | hotword-bucket mean WER | control-bucket total WER | target false-positive control rows |
|---:|---:|---:|---:|---:|
| no boost | 0.218355 | 0.4322 | 23.8241 | 0 |
| 1.0 | 0.178953 | 0.2746 | 23.8241 | 0 |
| 1.5 | 0.164657 | 0.2174 | 23.8241 | 0 |
| 2.0 | 0.160256 | 0.1998 | 23.8241 | 0 |
| 3.0 | 0.144078 | 0.1351 | 23.8241 | 0 |

Score `3.0` versus no boost: paired subset WER delta `-0.074278`, 95% CI `[-0.093356,-0.056268]`; all 54 hotword rows improved and none worsened. Exact target counts improved, including `FIC West` 1/54 → 46/54, `Ася Морозова` 15/36 → 36/36, and `WiFi` 0/54 → 33/54. Control output was unchanged except for one punctuation-only difference with equal WER. The application default is therefore `3.0` only when the user explicitly enters hotwords; rows without hotwords do not execute the boost path. A stress check with unrelated hotword `ZebraQuantumXylophone` still passes at score 3.0 without hallucinating that phrase.

### Independent edge heldout, run once after final choice

The final choice was fixed VAD `0.08/0.04`, dynamic VAD disabled, no gain, beam 4, explicit-hotword context score 3.0. The heldout split was then run once and not used for further tuning.

| rows | WER | CER | punct-aware WER | exact digit accuracy | first/last deletion rows | empty | duplicate pairs | timestamp violations | RTF p50/p95 | bridge peak RSS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 144 | 0.127503 | 0.072950 | 0.124031 | 0.898148 | 0 / 0 | 0 | 0 | 0 | 37.09x / 48.75x | 102,684 KiB |

By language: EN `0.123083`, RU `0.131921`, UK `0.127506`. Hotword buckets are poor without explicit hotwords, as expected; this is a baseline transcription measurement, not a claim that hotword terms are recognized without context. Raw output: `benchmark/results/edge-heldout-vad08-results.jsonl` and `edge-heldout-vad08-summary.json`.

## Synthetic degradation corpus

`generate_degradation_corpus.py` renders 36 licensed synthetic Piper base utterances into four deterministic variants (`clean`, `clip`, `echo`, `opus16k`; 144 rows total). The local generation manifest used for the measured run has SHA256 `5dd8a5f669ba822c9b09423f63762dd539e13edf9897287128167e13e23b1b61`; generated audio itself is not committed. These are controlled degradations, not natural accented speech, and were not used to tune thresholds.

| variant | rows | WER | CER | first/last deletion | empty | file RTF p50 |
|---|---:|---:|---:|---:|---:|---:|
| clean | 36 | 13.7690% | 9.1872% | 0/0 | 0 | 24.48x |
| clipping | 36 | 14.6856% | 9.4136% | 0/0 | 0 | 46.17x |
| echo | 36 | 17.1973% | 11.8499% | 0/0 | 1 | 43.62x |
| Opus 16 kbps | 36 | 13.5698% | 8.7926% | 0/0 | 0 | 34.35x |

Paired degraded-minus-clean WER deltas with bootstrap 95% CIs:

| comparison | mean delta | CI95 | better/worse/same rows |
|---|---:|---:|---:|
| clipping - clean | +0.9166 pp | [-0.2587, +2.2002] pp | 2/6/28 |
| echo - clean | +3.4283 pp | [+0.1443, +8.5116] pp | 3/9/24 |
| Opus16k - clean | -0.1992 pp | [-1.0780, +0.7358] pp | 3/2/31 |

Interpretation is deliberately narrow: echo is measurably harder in this corpus, clipping is directionally worse but not decisive at 36 rows, and 16 kbps Opus is not worse in this controlled sample. This does not justify changing VAD/gain or touching model weights. Raw rows and summaries: `benchmark/results/degradation-*`; paired comparisons: `compare-degradation-*-vs-clean.json`.

### Parent-death/orphan bridge fix

An orphan-process reproduction was found: if the parent UI died while a long inference job was active, the bridge intentionally waited for accepted jobs after stdin EOF and could remain as a multi-CPU, multi-GiB orphan. The bridge now installs a Unix parent-death watchdog (`PR_SET_PDEATHSIG` on Linux plus parent-PID polling). In a direct reproducer, a bridge processing the 30-minute Opus input at about 233% CPU was terminated within one second after `kill -9` of its parent process. Normal Blood CLI batch behavior still passes because the CLI parent waits for the child and does not die early.

## Reproducible Russian robustness corpus (2026-12-30)

`generate_robustness_corpus.py` creates 178 rows: 16 fictional Russian base scripts × 11 deterministic variants (176 speech rows) plus two 30-second digital non-speech controls. Variants are clean 16 kHz, 1.15×/1.35×/1.60× tempo perturbation, -24/-48 dB gain-reduced ordinary synthetic speech, two synthetic additive white-noise levels, and 8 kHz/24 kHz/44.1 kHz-stereo container/resampling variants. These are **not** human rapid speech or human whisper: fast rows are digital tempo perturbations and quiet rows are gain-reduced Piper output. No licensed/consented human whisper audio was available, so whisper remains BLOCKED rather than simulated.

The split is script-level and stratified: one heldout script per bucket, with every perturbation of that script kept in the same split. Result: 110 dev speech rows and 66 heldout speech rows plus 2 heldout non-speech controls. Manifest SHA256 `d77451046d3314e1f6ae5a746d6c8a2217ace9c4ca68090b126f030877f6438e`; per-file SHA256 and license/provenance metadata are committed in `benchmark/results/robustness-corpus-manifest.jsonl` and `robustness-corpus-provenance.json`. Speech is 100% synthetic Piper Dmitri; no private speech, real user data, music, or proprietary audio is used.

### File-mode robustness results

Fixed pipeline: beam 4, VAD `0.08/0.04`, no gain normalization, no hotwords, unchanged upstream weights.

| split | rows | WER (CI95) | CER (CI95) | exact digit acc. | digit-content acc. | proper-name acc. | first/last deletion | empty | timestamp violations | RTF p50/p95 | bridge peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev speech | 110 | 0.147309 [0.122165,0.176549] | 0.061296 [0.048681,0.076062] | 1.000000 | 0.968182 | 0.435065 (67/154) | 0 / 0 | 0 | 0 | 26.51x / 48.36x | 96,904 KiB |
| heldout speech | 66 | 0.230723 [0.186051,0.276082] | 0.135963 [0.109830,0.162048] | 0.444444 | 0.975758 | 0.181818 (10/55) | 0 / 0 | 0 | 0 | 27.22x / 35.84x | 95,080 KiB |

The two 30-second digital silence and white-noise controls are reported separately as `non_speech` in the machine-readable summary: both ended with empty hypotheses and WER 0, so long non-speech produced no hallucinated words in file mode. Exact digit accuracy and digit-content accuracy are intentionally separate: the heldout phone-like reference uses grouped written digits (`8 900 123 45 67`) while the recognizer often emits one continuous digit string (`8901234567`); exact formatting accuracy is low (`0.444`), but digit-content accuracy ignoring grouping is high (`0.976`). This is a number-formatting limitation, not hidden by the secondary metric.

Heldout bucket means expose the remaining hard cases: code-switch WER `0.3831`, proper names `0.2781`, digits/money/dates `0.4848` driven mainly by formatting/grouping, while quiet onset is `0.0210` and tongue twister `0.0779`. By variant, fast160 is hardest (`0.3087`), followed by rate8k (`0.2470`) and quiet48 (`0.2351`); first-word deletion remains zero in every measured variant. These small bucket/variant means are diagnostics, not independent tuning claims.

Raw artifacts: `benchmark/results/robustness-file-dev-*` and `robustness-file-heldout-*`.

### Realtime injected-live robustness results

These rows use realtime-paced `injectrt:` file input. They measure bridge/streaming behavior only and are **not** microphone or hardware latency evidence.

| split | speech rows | WER (CI95) | TTFP wall p50/p95 | final wall p50/p95 | post-input final p50/p95 | partial edit mean | replace events | first/last deletion | overflow rows |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | 10 | 0.152749 [0.063036,0.275429] | 0.836 / 1.104 s | 5.425 / 7.195 s | 0.347 / 0.750 s | 3.338 | 0 | 0 / 0 | 0 |
| heldout | 5 | 0.219879 [0.073725,0.372821] | 0.631 / 0.772 s | 5.527 / 5.983 s | 0.380 / 0.508 s | 3.528 | 0 | 0 / 0 | 0 |

The heldout realtime selection also included the 30-second silence control separately: it ran for 30.15 seconds wall time, emitted no partial or committed speech, and ended with an empty hypothesis. Because it is non-speech, it is excluded from the speech latency rows above. Post-input final latency is derived as `time_to_final_wall - manifest duration`; it includes harness startup/pacing jitter and is therefore an upper-bound operational measurement rather than a pure decoder timestamp. Live small-sample CIs are wide; do not compare them with the larger file-mode split as if they were the same workload.

A separate 30.582-second committed synthetic paragraph fixture produced one upstream `replace` event at live finish. The replacement was consumed by the corrected harness/UI path; word-content edit distance versus the pre-replacement committed words was `0` in this fixture (the change was paragraph/formatting structure), and fixture WER was `0.208955`. Stress separately requires newline pseudo-words in the replacement and validates that the UI/CLI do not drop the event. Raw artifacts: `robustness-live-dev-*`, `robustness-live-heldout-*`, `robustness-live-replace-*`, and `fixtures/piper-ru-paragraphs-reference.txt`.

### Capture failure mocks and resampling regression

`bridge_stress.py` now passes 16/16 checks. In addition to the previous malformed-input, silence/noise, cancellation, repeated-session, virtual-null backpressure, pause/resume, and replacement checks, deterministic local mocks verify:

- `mock:denied` returns a terminal permission-denied error without starting capture;
- `mock:no-device` returns a terminal missing-device error without starting capture;
- `mockunplug:<file>` starts labelled simulated input, emits a concrete mock hot-unplug error after about 1.5 seconds, and finishes the request instead of hanging;
- `mockdropout:<file>` drops about one second of input without a stream error and completes cleanly, with the largest observed input-timestamp gap `1.224 s`.

These mocks deliberately do not claim OS permission prompts, real device removal, or microphone capture. Rust unit tests also cover mono downmix validation and streaming resampler finite/duration behavior for 8, 24, 44.1, and 48 kHz input; actual cpal hardware-rate capture remains hardware-blocked.

## Raw artifacts

- Synthetic dev/heldout rows and summaries: `dev-beam*`, `heldout-beam4-*`
- Injected-live rows: `live-injected-dev-*`, `edge-live-*`, `edge-quietlive-*`
- Natural FLEURS rows: `fleurs-validation-beam4-*` plus `fleurs-validation-error-taxonomy.json`
- Independent edge rows: `edge-dev-*`, `edge-heldout-vad08-*`, `edge-hotword-*`
- Paired/bootstrap comparisons: `compare-*.json`
- Stress and long-form artifacts: `bridge-stress-*.json`, `long30-*`, `long60-two-pass-*`
- Degradation rows/comparisons: `degradation-*`, `compare-degradation-*`
- Realtime desktop+bridge soak/profile: `desktop-soak-realtime30-*`, `desktop-soak-realtime3-panel-*`, `desktop-soak-realtime1-nopanel-*`, `desktop-soak-prefix-before-ui-polling-fix.json`
- Robustness corpus/results: `robustness-*` plus the committed manifest/provenance
- Dataset/license notes: `DATA_LICENSES.md`

## Reproduce

```bash
python3 scripts/download_models.py --dir models
python3 -m pip install --user piper-tts
python3 scripts/download_tts_voices.py --out benchmark/tts-voices
PATH="$HOME/.local/bin:$PATH" python3 scripts/generate_synth_corpus.py \
  --out /tmp/tiny-corpus-900 --voice-dir benchmark/tts-voices --workers 8
python3 scripts/benchmark_file.py /tmp/tiny-corpus-900/manifest.jsonl \
  --out /tmp/tiny-bench-dev --split dev --beam 4
python3 scripts/compare_benchmarks.py BASELINE/results.jsonl CANDIDATE/results.jsonl

# 178-row Russian robustness corpus and measured splits
PATH="$HOME/.local/bin:$PATH" python3 scripts/generate_robustness_corpus.py \
  --out /tmp/tiny-robustness-corpus --voice-dir benchmark/tts-voices --workers 8
python3 scripts/benchmark_file.py /tmp/tiny-robustness-corpus/manifest.jsonl \
  --out /tmp/tiny-rob-dev --split dev --beam 4 --vad-on 0.08 --vad-off 0.04
python3 scripts/benchmark_live_injected.py /tmp/tiny-robustness-corpus/manifest.jsonl \
  --out /tmp/tiny-rob-live-heldout --split heldout --per-lang 6 --vad-on 0.08 --vad-off 0.04
```

## Remaining measurement gaps

- Natural FLEURS validation en/ru/uk is measured above. Common Voice 17 is not integrated: the former Hugging Face dataset is empty and Mozilla now distributes Common Voice exclusively through [Mozilla Data Collective](https://community.mozilladatacollective.com/faq-can-i-get-the-common-voice-or-other-mdc-datasets-from-other-platforms-like-github-or-hugging-face/) access credentials/terms. No credential was requested or used in this session; the fixed natural-speech evidence is therefore the complete licensed FLEURS validation split plus the independent synthetic corpus.
- No macOS or Windows measurements are claimed. The realtime wall-clock injected soak is measured above, but it is still not microphone hardware evidence.
- Synthetic TTS errors must not be generalized to human speech.
