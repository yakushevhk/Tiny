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

Raw output: `benchmark/results/fleurs-validation-beam4-results.jsonl` and `fleurs-validation-beam4-summary.json`.

## Long-form bounded-memory check

Generated input: the tiny CC0 RU synthetic fixture repeated continuously to approximately 30 minutes of 32 kbps Opus audio. It is a stress input, not a meaningful WER corpus; the single reference intentionally does not match the repeated hypothesis, so WER is meaningless and omitted.

| workload | audio processed | elapsed | RTF | bridge RSS end | bridge RSS peak | threads end/peak | errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| one 30 min file | 1805.6 s | 33.889 s | 53.28x | 82,488 KiB | 95,296 KiB | 4 / 6 | 0 |
| same file twice sequentially in one bridge process | ~3611 s | 89.790 s total | 43.46x mean row | 83,848 KiB | 99,480 KiB | 4 / 6 | 0 |

End RSS differs from peak by allocator/model-cache behavior; the important result is no runaway growth across approximately 60 minutes of audio in one process. Raw output: `benchmark/results/long30-*.json` and `long60-two-pass-*.json`.

## Stress findings already fixed

1. Opus-in-Ogg was whitelisted but Symphonia 0.6 has no Opus decoder. A controlled ffmpeg subprocess fallback now streams PCM without shell interpolation, with stdin closed, byte caps, cancellation propagation, and bounded runtime. Before the fix all Opus rows errored; after it the eight-row sample matched clean-row WER.
2. Cancellation during ffmpeg fallback decode returned a wrapped error and no terminal `done` event. Cancellation is now preserved as a terminal cancelled result. `scripts/bridge_stress.py` passes 11/11 checks: silence and white noise produce zero words; garbage/unknown/truncated files error clearly; corrupt model hash is rejected; queued cancellation works and the other job survives; repeated file sessions complete; an unrelated hotword boost is not hallucinated; virtual capture backpressure and injected pause/resume semantics pass. Raw output: `benchmark/results/bridge-stress-final.json`.
3. Streaming file decode/inference now feeds upstream `tinyasr::Transcription` incrementally instead of materializing decoded audio and pushing it in one call. This is required for bounded long-form memory behavior; exact 30-minute measurements are recorded below when present.

## Raw artifacts

- `benchmark/results/dev-beam4-baseline-results.jsonl`
- `benchmark/results/dev-beam1-results.jsonl`
- `benchmark/results/dev-beam8-results.jsonl`
- `benchmark/results/dev-beam4-eou-experiment-results.jsonl`
- `benchmark/results/compare-*.json`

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
```

## Remaining measurement gaps

- Natural speech FLEURS/Common Voice full splits are not yet downloaded/evaluated in this public project.
- No macOS or Windows measurements are claimed.
- Synthetic TTS errors must not be generalized to human speech.
