# Runtime optimization and local dictionary evidence

This report is the implementation-round companion to `MODEL_FORENSICS.md`. It uses the same fixed upstream `en-ru-uk` model artifact (`78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69`). No weights were trained, fine-tuned, requantized, repacked, or architecturally changed.

## Exact baseline and host

- Baseline source SHA: `cb9c6b0ae4b83c93c958c76b26a6e255e986c2de`.
- Baseline CI recorded before this round: Linux x86_64 job `163155542185` success; macOS arm64 job `163155542664` cancelled before runner assignment with zero steps/logs, so no new macOS claim was made at baseline. Earlier same-code macOS compile/injected smoke was green at `0093b34717d16de8556c602a4f9ec266c86831c5`.
- Candidate implementation SHA: `83ec9cc74be361ec4675c3bfff49bacad628ece1`. A following docs-only commit records this exact value; the authoritative final PR head is the later commit shown in the pull request.
- Host: Linux x86_64 VM, 8 logical CPUs, CPUID model string `Intel(R) Xeon(R) Processor`, AVX2/FMA present, AVX-512/VNNI absent, Rust 1.100.0, Blood 0.0.26, ffmpeg 4.4.2. CPU details are embedded in the JSON artifacts. No controlled ARM runner was authorized/available; no ARM or AVX-512 performance claim is made.
- Primary fixed file input: `fixtures/piper-ru-paragraphs.flac`, 30.582 s, SHA256 `35afef2ab583b66044c4cd2f0ed3289a9785bc2cc67fd3b12cefdc1ecfa7bd7d`.
- Live measurements use `injectrt:` realtime-paced injected files. They are not microphone evidence.

## Integer GEMM, dequantization, and thread-pool profile

The inherited forensic profile on the fixed 30.582 s file showed grouped integer GEMM/dequantization at 53.36% of samples and thread-pool synchronization/spin/wait at 19.16%. The upstream AVX2 implementation already uses exact integer `vpmaddubsw`/`vpmaddwd` kernels; this host exposes AVX2/FMA but not AVX-512/VNNI, so no unverified SIMD improvement is claimed.

Thread-count sweep on the unchanged runtime, same audio, repeated rows, 4-thread reference:

| threads | wall mean | wall p95 | CPU-seconds mean | RSS peak | output |
|---:|---:|---:|---:|---:|---|
| 1 | 1.358 s | 1.517 s | 1.356 | 79,608 KiB | identical hash |
| 2 | 0.867 s | 0.995 s | 1.366 | 82,352 KiB | identical hash |
| 4 | 0.645 s | 0.704 s | 1.478 | 90,880 KiB | identical hash |
| 8 | 0.624 s | 0.686 s | 2.156 | 101,344 KiB | identical hash |

Four threads remained the practical default: eight threads improved wall time only slightly while increasing CPU cost by about 46% and peak RSS by about 11.5% in this measurement. Idle CPU after inference was zero in the 2 s idle windows.

Multi-minute file path check on `/tmp/tiny-forensic-5min.flac` (305.820 s input), repeated transcription in one bridge process:

| threads | wall mean/p95 | CPU-seconds mean | peak RSS | idle CPU | output |
|---:|---:|---:|---:|---:|---|
| 1 | 11.343/13.774 s | 11.343 | 80,124 KiB | 0 over 2 s | identical hash |
| 4 | 5.871/6.104 s | 13.837 | 92,656 KiB | 0 over 2 s | identical hash |

Normal-mode candidate output hash for the fixed 30.582 s file is `4b119024ed73ff986f9d5f13c96bf4ac400329b7300ab9d5e8dcae7ccdd99907`, exactly equal to the pre-change baseline hash. Fast low-CPU is a live-only opt-in and is not used in these file rows. Raw evidence: `research/runtime-opt/results/thread-sweep-5min-file.json`, `thread-sweep-final-normal.json`.

### Serial/parallel cutoff, granularity, spin: rejected

Experimental host-only knobs were used only to measure the upstream pool; defaults were not changed. The best sequential file sweep combination (`MIN_WORK=1 MiB`, two tasks per thread, no worker spin) appeared promising in non-interleaved order, but alternating baseline/candidate measurement invalidated it as a shippable optimization:

- 30 alternating pairs, same 30.582 s input, output hash identical in every row.
- Candidate CPU ratio mean `0.906` / median `0.887` (about 9–11% less CPU), below the required 15% improvement.
- Candidate wall ratio mean `1.101` / median `1.030` (worse latency), and wall p95 also worse (`1.192 s` vs `1.093 s` baseline in the alternating run).
- RSS end mean differed by about 1% but p95 was noisy; no reliable memory gain.

Decision: rejected and rolled back. The final runtime keeps upstream serial/parallel cutoff, granularity, buffer/cache layout, and adaptive spinning. Raw evidence: `research/runtime-opt/results/thread-pool-interleaved.json`, `thread-sweep-*.json`; scripts: `research/runtime-opt/scripts/thread_sweep.py`, `interleave_pool_test.py`. A benchmark-only reconstruction of the rolled-back patch is preserved at `research/runtime-opt/patches/pool-tuning-experiment.patch`; it is not applied to the shipped source. To reproduce the rejected experiment, apply it temporarily, rebuild the bridge, then run the interleaving script with the documented environment values.

## Fast low-CPU live mode

The implemented opt-in live mode uses upstream `tinyasr::Options.low_cpu`: mid-sentence full-context refreshes use greedy beam 1, end-of-sentence/final passes keep normal beam 4, EOU is evaluated once per pause on a shorter window, EOU cost is included in the redecode budget, and periodic second-pass cadence is relaxed. This is a scheduling/decoding-budget mode, not a model or architecture change. It is off by default; normal mode remains unchanged.

Paired validation evidence (n=10 matched dev rows; realtime injection, not microphone; same audio order, 4 threads):

| metric | normal | fast low-CPU | paired result |
|---|---:|---:|---|
| WER | 0.152749 | 0.152749 | 0, CI95 [0,0]; all rows text-identical |
| time to first partial mean | 0.848 s | 0.658 s | -0.190 s, CI95 [-0.291,-0.072] |
| time to first partial p50/p95 | 0.841/1.031 s | 0.605/0.886 s | p50 -28%, p95 -14% |
| post-input finalization mean | 0.334 s | 0.252 s | -0.082 s, CI95 [-0.116,-0.044] |
| post-input finalization p50/p95 | 0.354/0.412 s | 0.253/0.317 s | p50 -29%, p95 -23% |
| partial events mean | 14.6 | 11.1 | -3.5, CI95 [-4.6,-2.4] |
| partial correction/edit total mean | 44.4 | 41.6 | -2.8, CI95 [-5.6,0.0]; no statistically proven regression |
| process-tree CPU | 35.50 CPU-s over 52.95 s wall | 19.89 CPU-s over 52.36 s wall | -44.0% CPU-seconds |
| peak RSS | 119,800 KiB | 107,912 KiB | -9.9% |
| overflow rows / first/last deletion | 0 / 0/0 | 0 / 0/0 | unchanged |

Acceptance decision: keep the opt-in fast mode. It clears the >=15% CPU-seconds target at exactly equal WER on this paired corpus and improves post-input finalization p95 by 23%. It does not clear a 20% TTFP-p95 target, but the CPU criterion is independently sufficient under the agreed acceptance rule. Raw evidence: `research/runtime-opt/results/live-lowcpu-paired.json`, `live-pair-normal/summary.json`, `live-pair-lowcpu/summary.json`, and `live-pair-*-resources.json`.

Multi-minute fast-mode live soak: 305.827 s of audio realtime-injected in 306.011 s wall through `injectrt:` (not microphone), 122.25 bridge CPU-seconds (39.95% average of one logical core), peak RSS 98,624 KiB, end RSS 82,832 KiB, 507 partial events, 50 commit events, and zero overflow/audio-drop events. Raw evidence: `research/runtime-opt/results/live-long-lowcpu-5min.json`; script `research/runtime-opt/scripts/live_long_soak.py`.

## Local opt-in dictionary

Implemented in Blood UI and CLI:

- Off by default; explicit opt-in toggle.
- Editable comma-separated phrases, named local profiles, explicit Load/Save.
- Local config only, owner-only file permissions; no upload, telemetry, or network use.
- Validation rejects more than 32 phrases and applies a conservative whitespace-word length guard before saving/starting recognition; upstream remains the final authority for its exact 1–12 BPE-token phrase filter.
- CLI accepts `--dictionary PATH` in addition to `--hotwords`; dictionary entries are local file input supplied by the caller.

Paired dev file benchmark: 218 rows, synthetic licensed/self-generated speech plus two 30 s non-speech controls; fixed manifest SHA256 `3703370e657918b3b2a91c4e0cb1f4f8d2353cbbe33fe05bc71d2fb7ae2c4b26`; buckets cover normal/clean, digital fast135, quiet24/36/48 (not whisper), noise20db, entities, code-switch, connected speech, and digits/money. Dictionary entries were `Ася Морозова,Nokia,WiFi,FIC West,Amber Vale,ticket,deploy,код подтверждения,confirmation code,код підтвердження`, context score 3.0.

| metric | no dictionary | dictionary | paired result |
|---|---:|---:|---|
| WER | 0.217411 | 0.140786 | -0.076625, CI95 [-0.095011,-0.058667] |
| CER | 0.125219 | 0.103216 | -0.022003, CI95 [-0.026865,-0.017304] |
| entity precision | 1.0 | 1.0 | no false positive entities |
| entity recall | 0.325397 | 0.701058 | +0.375661 |
| digit exact accuracy | 0.745370 | 0.745370 | unchanged |
| digit content accuracy | 0.947437 | 0.947437 | unchanged; dictionary entries intentionally contained no exact digit strings |
| non-speech controls nonempty | 0/2 | 0/2 | no hallucinated insertion |

Rows improved/unchanged/worse by WER: 61/156/1. The one worse row was `edge-en-15-quiet24`: the candidate changed `Well, basically` to `While basically`; this is a documented shallow-fusion side effect, not a false entity insertion.

Final heldout file benchmark: 144 untouched edge-heldout rows. Negative-control rows are not part of that historical heldout split, so the silence/noise insertion evidence above remains the dev negative control.

| metric | no dictionary | dictionary | paired result |
|---|---:|---:|---|
| WER | 0.127503 | 0.094498 | -0.033005, CI95 [-0.049336,-0.018353]; better/same/worse 18/125/1 |
| CER | 0.072950 | 0.061758 | -0.011192, CI95 [-0.017300,-0.005589]; better/same/worse 17/127/0 |
| entity precision | 1.0 | 1.0 | no false positive entities |
| entity recall | 0.380952 | 0.666667 | +0.285714 |
| digit exact accuracy | 0.898148 | 0.898148 | unchanged |
| digit content accuracy | 0.983025 | 0.984568 | +0.001543, CI95 [0,+0.004630]; 53/54 rows unchanged |

The single heldout WER-worse row was `edge-en-36-noise20db`: dictionary biasing correctly produced the in-reference phrase `confirmation code` and repaired the digit sequence to 1784, but capitalization/grouped-digit punctuation made normalized WER `0.428571 -> 0.5`; this was not a false insertion. Heldout hotword-bucket WER improved in every clean/fast135/quiet24/36/48/noise20db row across RU/EN/UK; raw per-bucket values are in `research/runtime-opt/results/dictionary-heldout-paired.json`.

Dev hotword-bucket WER improvement was also consistent across clean, fast135, quiet24/36/48, and noise20db for RU/EN/UK; raw per-bucket intervals are in `research/runtime-opt/results/dictionary-dev-paired.json`. Human whisper and natural fast-speech corpora remain BLOCKED: quiet variants are gain-reduced normal synthetic speech, and fast variants are digital tempo perturbations, not human whisper or naturally fast speech.

## Streaming cadence, EOU, timestamps, confidence

- Corrected the vendored `model.rs` streaming comment: pinned `en-ru-uk` uses a 32-feature-frame step = 320 ms and a 45-frame window = 450 ms, not the stale 640 ms text.
- Normal live mode cadence is unchanged. Fast low-CPU mode intentionally relaxes periodic full second-pass cadence; measured partial correction events did not increase in the paired run, but this remains a latency/refresh-rate tradeoff and is opt-in.
- Existing cancellation, overflow/drop counters, bounded capture queue, timestamp monotonic validation, and long-session behavior are covered by `bridge_stress.py`, live benchmark JSON, and soak artifacts. New token-logp regression coverage asserts opt-in behavior.
- `token_logp` is now optionally exposed in bridge JSON and exported JSON only when requested. It is the raw log-probability of the word's last emitted token. It is not a calibrated confidence probability, not comparable as a percent, and must not be thresholded as accuracy without a separate calibration dataset. Default output omits it at bridge runtime; exported JSON uses `null` when it was not requested because the current Blood JSON encoder cannot omit struct fields conditionally. Exported JSON also carries machine-readable `token_logp_semantics` and `token_logp_calibrated:false` fields.

## Validation on the final working tree

- Blood: `check` pass, `lint` zero findings, `test transcript_tests.blood` 9/9, native `build` pass.
- Rust bridge: `cargo fmt --check` pass, `cargo test --release` 7/7, `cargo clippy --release -- -D warnings` zero warnings, `cargo build --release` pass.
- Black-box bridge: `scripts/bridge_stress.py` 18/18, including token-logp opt-in/default omission and low-CPU realtime-injected cancellation; raw artifact `research/runtime-opt/results/bridge-stress-runtime-opt.json`.
- Smoke/consistency: `bridge_smoke.py` pass and benchmark consistency 0 mismatches.
- CLI dictionary/confidence smoke: `--dictionary` plus `--confidence` produced 62/62 words with numeric `token_logp`; default export produced 62/62 `null` values plus explicit uncalibrated/false metadata. Raw artifacts `cli-confidence-smoke.json` and `cli-default-smoke.json`.
- Native UI: final rebuilt Blood executable launched on Linux; dictionary/profile/fast/logp controls rendered in both themes and explicit Quit exited without a bridge process. Screenshots `docs/screenshots/dictionary-fast-logp-black.png`, `dictionary-fast-logp-white.png`, and `dictionary-load-restore-black.png`.

## Rollback and preservation

- Rejected pool tuning was rolled back; no hidden runtime dependency or environment variable is required by the app.
- Normal mode remains the default and preserves prior behavior.
- Dictionary and fast low-CPU mode are explicit opt-ins.
- Raw artifacts and scripts are under `research/runtime-opt/`; screenshots are under `docs/screenshots/`.

## Limitations and blocked evidence

- Real microphone capture, OS permission prompts, device hot-unplug, macOS manual GUI/mic, Windows runtime, and controlled ARM performance remain blocked/unclaimed in this VM.
- Human whisper, naturally fast human speech, and accent-labelled Russian speech remain BLOCKED because no licensed/consented corpus is locally available. Quiet rows are gain-reduced synthetic normal speech; fast rows are digital tempo perturbations unless explicitly documented otherwise.
- Fast mode did not reach a 20% TTFP-p95 reduction; it is kept because it exceeded the independent >=15% CPU-seconds reduction criterion at exactly equal paired WER/output on n=10.
- The Blood UI applies a transparent whitespace-word guard before starting recognition, but exact BPE phrase validity is still enforced inside upstream tokenization; there is no separate UI-side BPE validator yet.
- The evaluated dictionary did not contain exact digit strings, so digit metrics demonstrate no regression rather than a numeric-formatting improvement.
- Exported JSON cannot omit `token_logp` when absent because of the current Blood JSON struct encoder; it uses `null` plus explicit uncalibrated/false metadata.
