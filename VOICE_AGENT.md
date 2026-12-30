# Voice-to-agent milestone report

Status: implementation and reproducibility evidence for the owner-authorized milestone after verified `5e0de740169a3b9e406cac856b7dbbb9cefec9cb`. This document is evidence-first: injected realtime audio is not microphone evidence, the agent is a local mock, and digital quiet/fast fixtures are not human whisper or natural fast human speech.

## Implemented scope

- Native Blood Agent mode (`Ctrl+3`) with live partials, a visible record/PTT state, editable draft, re-record, undo, and two explicit send steps: review then confirm.
- Native press/release push-to-talk control. `Ctrl+Space` is a local explicit PTT toggle shortcut; Blood/Linux system-wide hotkeys remain unsupported, so there is no claim of a global hotkey.
- Local mock-agent JSONL storage only after confirmation. No automatic send, no network, no real action. Storage is owner-only, capped at 100 records, and undo restores draft text but intentionally does not erase the audit record.
- Configurable live VAD on/off thresholds and bounded silence auto-stop (`0` disabled or `500..=10000 ms`). Invalid values are rejected before capture startup.
- Compact standard native status window (`Ctrl+O`) with push-to-talk state/control. It is not an OS compositor overlay because the tested official Blood floating/overlay modes render black on the Linux X11 fallback.
- Low-CPU-only terminal stream-flush skipping in the vendored runtime: the pinned live path never consumes tokens returned by the terminal `stream.finish()` because the conservative final full-context re-decode still runs, so that dead streaming tail compute is skipped only in opt-in low-CPU mode. Normal mode is unchanged; weights and architecture are unchanged.
- Opt-in fast realtime scheduling for low-CPU live mode in the bridge: full-context re-decode onset `80 ms`, initial cadence floor `80 ms`, adaptive backoff to `640 ms` after `800 ms` of detected voice, and final-pass beam `3`. Explicit rollback values are onset `200 ms`, cadence `640 ms`, backoff `0`, final beam `4`; the vendored library defaults remain upstream-conservative. Final selection is adaptive beam3 based on the paired n=110 gate below; conservative rollback remains explicit.

## Reproducible evidence

Raw artifacts are copied under `research/voice-agent/results/`. Main commands are in `research/voice-agent/scripts/run_voice_agent_eval.sh`; paired baseline/candidate latency commands and exact binary provenance are recorded below after the final run.

## Results

Baseline verified-binary realtime injected n=110 (trimmed fixtures, 100 ms pre-roll retained, four threads, low-CPU upstream cadence): TTFP capture-start p50/p95 `0.604/0.624 s`; TTFP after onset `0.487/0.520 s`; strict stable word after onset `0.488/0.537 s`; eventual exact-prefix after onset `1.142/3.150 s`; final after input EOF `0.263/0.411 s`; WER `0.149259`; overflow rows `0`.


### Completed paired n=110 realtime Pareto evidence

| configuration | WER mean delta | TTFP onset p50/p95 | strict stable onset p50/p95 | final-after-input p50/p95 | CPU integral | decision signal |
|---|---:|---:|---:|---:|---:|---|
| verified baseline low-CPU cadence | `0.149259` | `0.487/0.520 s` | `0.488/0.537 s` | `0.263/0.411 s` | `267.07 CPU-s` | baseline |
| onset80/refresh80/final beam2 | `+0.164 pp` (CI95 `[-0.550,+0.885] pp`) | `0.131/0.315 s` | `0.232/0.619 s` | `0.190/0.277 s` | `523.41 CPU-s` | final-latency target passes by relative improvement, but stable p95/CPU/non-inferiority fail |
| onset80/refresh160/final beam2 | `+0.107 pp` (CI95 `[-0.637,+0.845] pp`) | `0.165/0.397 s` | `0.266/0.710 s` | `0.192/0.274 s` | `479.49 CPU-s` | slightly lower CPU, but worse TTFP/stable tail; rejected |
| adaptive onset80/refresh80, warmup800 then backoff640, final beam2 | `+0.107 pp` (CI95 `[-0.634,+0.848] pp`) | `0.131/0.328 s` | `0.235/0.510 s` | `0.182/0.267 s` | `285.31 CPU-s` | best practical balance: final target passes, TTFP/stable mean improve greatly, CPU near baseline; strict stable p95 target still missed |
| adaptive onset80/refresh80, warmup800 then backoff640, final beam3 | `-0.206 pp` (CI95 `[-0.708,+0.270] pp`) | `0.131/0.316 s` | `0.224/0.508 s` | `0.208/0.295 s` | `294.56 CPU-s` | selected candidate: quality non-inferior within 0.5 pp by upper paired CI, final p95 improves 28.4%, TTFP p95 improves 39.3%; strict stable p95 improves only 5.6%, CPU rises 10.3% |

The stable-p95 regression in non-adaptive fast modes is concentrated in one acoustically uncertain proper-name script repeated across variants: fast partials expose real corrections that sparse slow partials never displayed. Adaptive warmup/backoff removes that p95 regression (`0.510 s` vs baseline `0.537 s`) and halves mean strict-stable latency (`0.266 s` vs `0.512 s`), but the owner's p95 `<=250 ms` / `>=25%` target is still missed. The remaining tail is acoustic/model-evidence limited: for several inputs the final first word is not repeated/stable until roughly 500 ms of speech has been observed, so cadence alone cannot honestly make it stable at 250 ms. Sparse display can hide corrections, but Tiny does not treat that as accuracy improvement.

Revision-rate tradeoff on the same n=110 rows: baseline mean `39.25` word-edit distance units across consecutive partials (`2.85` per final recognized word; `10.45` partials/row), adaptive beam3 mean `53.03` (`3.84` per final word; `17.85` partials/row). Per-audio-minute extrapolation is `500.86` vs `681.97` edits/minute but is inflated by short utterances. Thus faster/cadence-rich partials improve onset/final latency at the cost of more visible revisions. Stable-prefix/hide-tail display is a separate tradeoff and is not silently equated with recognition stability.

## Realtime architecture and profiling notes

Exact pinned streaming cadence is unchanged: feature frames are 10 ms, the streaming step is 32 feature frames (`320 ms`), and the first streaming window is 45 feature frames (`450 ms`). The 80/120/160/240/320 ms sweep in this round is therefore **not** an encoder-chunk cadence rewrite. It is a full-context re-decode onset/cadence sweep over audio lengths the non-streaming decoder can already process. Arbitrarily smaller streaming encoder chunks would require changing trained streaming semantics/cache alignment and is not claimed as supported.

The important measured distinction is:

- streaming first token/window floor: first 450 ms feature window plus inference;
- full-context first useful partial: bounded by VAD onset evidence, the upstream low-CPU 640 ms re-decode floor, and re-decode compute;
- final text: input EOF/release plus the final full-context re-decode; the low-CPU terminal streaming tail flush is dead compute in this pinned path because its tokens are not consumed before that final re-decode.

Prior forensic perf grouping on the pinned runtime attributed approximately 53.36% of grouped samples to integer GEMM/dequant kernels, 19.16% to thread-pool synchronization/spin/wait, 9.7% to encoder/frontend nonlinearities/convolution taps, 2.12% to decoder/joiner/TDT search, 0.67% to feature extraction/VAD, and 0.28% to tinypar paragraphing. The realtime-specific source-level copy/allocation review additionally identifies repeated full-context `compress` audio/map construction as the largest re-decode copy, small per-frame allocations, and a bounded 45x80 f32 feature-window copy per streaming chunk. The final n=110 candidate/baseline CPU comparison below decides whether the latency gain is worth its scheduling cost; no unverified SIMD or allocation claim is made. CPU seconds are computed as a positive per-interval process-tree CPU integral, not first/last cumulative jiffies, because a child process's cumulative jiffies disappear when that child exits.

| stage | exact current implementation point | measured/known constraint |
|---|---|---|
| capture buffering/backpressure | `bridge/src/live.rs:17-18`, `bridge/src/live.rs:206` | bounded 64-chunk producer queue plus fixed 512-sample inference chunks; overflow is counted, not silently dropped |
| resampling | `bridge/src/live.rs:11`, `bridge/src/live.rs:290` | live capture resamples streaming input to 16 kHz; injected benchmark files are pre-decoded to 16 kHz |
| VAD cadence | `vendor/tinyasr/src/session.rs:571` | standalone Silero input is processed in 32 ms chunks inside the session frame path |
| streaming encoder cache/cadence | `vendor/tinyasr/src/model.rs:2545`, `vendor/tinyasr/src/model.rs:2613`, `vendor/tinyasr/src/model.rs:2679` | fixed 320 ms step/450 ms first window with encoder embedding/cache carry-over; unchanged |
| full re-decode onset/cadence | `vendor/tinyasr/src/session.rs:642-655` | upstream low-CPU floor 640 ms; fast experiment uses runtime-only onset/cadence controls |
| full re-decode beam | `vendor/tinyasr/src/session.rs:389-398` | upstream mid-sentence low-CPU greedy; final beam independently rollbackable |
| re-decopy/copy | `vendor/tinyasr/src/session.rs:668` | full-context compression constructs audio/index mappings every re-decode; largest identified runtime copy |
| terminal stream finish | `vendor/tinyasr/src/session.rs:191-214` | terminal streaming-tail tokens are not consumed before final full re-decode in this pinned live path; skipped only in low-CPU mode |

## 30-minute adaptive realtime soak

Exact-binary realtime injected soak on `/tmp/tiny-long-30min.opus`: `1804.9667 s` audio in
`1806.2500 s` wall, `799.44` process CPU-s (`44.26%` average; interval CPU p50/p95/max `43.80/51.18/61.66%` of one logical core), peak RSS
`98,648 KiB`, end RSS `85,792 KiB`, peak threads `8`, RSS p95 about `98,180 KiB`, partials `6226`, commits `740`, replace
events `1`, overflow/audio-drop events `0`. This is realtime-paced injection, not microphone
evidence. The invoking command omitted explicit redecode knobs after the bridge defaults were
baked, so the raw JSON records zero-valued fields; in the exact bridge binary those zeros select
the documented adaptive defaults onset80/refresh80/backoff640/warmup800/finalbeam3.

## Negative controls and human relative-fast evidence

100/100 deterministic realtime silence/white/pink/brown-noise controls were valid with adaptive
beam3: all hypotheses empty, WER `0`, zero revisions/commits/replaces, zero overflow rows;
post-input final p50/p95 `0.065/0.115 s`. These are synthetic controls, not acoustic proof for
every real microphone noise environment.

A supplementary public-license human speech check selected the top rough speaking-rate Russian
FLEURS validation rows available locally (24 rows, CC-BY-SA-4.0, mean `2.391` reference words/s over full file duration and posthoc mean `2.871` words/s over recognized speech span;
relative-fast within FLEURS, not labelled exceptionally fast speech and not redistributed).
File-mode baseline without dictionary: WER `0.052532` CI95 `[0.030252,0.077153]`, CER `0.013501`,
digit accuracy/content `1.0`, first/last deletion `0/0`, RTF p50/p95 `48.07/56.03x`.
Realtime adaptive beam3 on the same 24 rows: WER `0.051152` CI95 `[0.029632,0.076778]`, zero overflow rows; TTFP after detected onset p50/p95 `0.158/0.786 s`; strict stable word after onset `0.484/0.937 s`; final after input EOF `0.077/0.290 s`; CPU integral `116.79 CPU-s` over `221.08 s` wall, peak RSS `145,324 KiB`. Leading silence explains much larger capture-start TTFP (`1.002/1.438 s`), so onset-relative values are the meaningful comparison. This confirms the stable-word latency limitation on licensed human speech, not only synthetic fixtures.

## Local streaming reference comparison

Only one streaming Russian reference model was available locally: `vosk-model-small-ru-0.22`
(Apache-2.0, lowercase/no punctuation output). No local whisper.cpp, sherpa-onnx Zipformer, or
GigaAM streaming model was found, so there is no broader speed crown claim. On the same 20-row
stratified synthetic screening fixtures and same VM, Vosk small had WER `0.502559` vs Tiny
adaptive `0.163333`; TTFP after onset p50/p95 `0.575/0.791 s` vs Tiny `0.134/0.258 s`;
final-after-input `0.017/0.051 s` vs Tiny `0.194/0.352 s`. Vosk stable-first-word onset was
`5.380/6.920 s` with 19/20 coverage, but this is not perfectly comparable because Vosk partial
segmentation/reset semantics differ. Thus Tiny is much more accurate and faster to useful partial
here, while Vosk small finalizes faster after input EOF. This is availability/quality evidence,
not a claim about larger Vosk models or all streaming ASR.

## Confidence/adaptive-beam note

`token_logp` remains an opt-in raw diagnostic, not calibrated confidence. It is omitted by default,
has no accuracy threshold semantics, and was not used for adaptive beam decisions in this round.
Adaptive behavior currently means measured time/voice-activity backoff plus separate live/final beam
rollback controls, not confidence-based inference. Incremental full-context prefix caching was not
adopted because the open-sentence full-context encoder is non-causal; the existing streaming encoder
cache is used unchanged.

## Honest limits

- No real microphone, permission prompt, device hot-unplug, macOS manual GUI/mic, or Windows runtime evidence exists in this VM.
- No human whisper corpus, accented Russian corpus, or explicitly labeled exceptionally-fast natural Russian corpus was available. The FLEURS subset above is only relative-fast within public validation. Quiet rows are digital gain reduction; synthetic fast rows are digital tempo perturbations.
- Injected sample-rate variants are decoded to 16 kHz before injection, so they do not exercise the live capture resampler. Resampler correctness is covered separately by unit tests, not live latency evidence.
- Very early partials can be acoustically unstable or wrong before enough speech evidence arrives. Therefore TTFP is reported separately from the strict stable-first-word metric; fast TTFP alone is not treated as stable recognition.
- The mock agent is intentionally not an agent framework and cannot execute actions.
- Undo is draft editing recovery, not deletion of the already confirmed local audit record.

## Russian robustness slices (file mode, unchanged this round)

The file pipeline is unchanged by the live-only adaptive scheduling work, so the verified n=110 synthetic dev corpus results remain applicable rather than being rerun unchanged. Overall: WER `0.147309` CI95 `[0.122165,0.176549]`, CER `0.061296`, digit-content accuracy `0.968182`, proper-name exact `67/154`, first/last deletion `0/0`.

| variant | WER | CER | digit-content | proper exact |
|---|---:|---:|---:|---:|
| clean16k | 0.1445 | 0.0527 | 0.950 | 6/14 |
| fast115 digital | 0.1349 | 0.0600 | 1.000 | 7/14 |
| fast135 digital | 0.1494 | 0.0695 | 0.950 | 6/14 |
| fast160 digital | 0.1975 | 0.1102 | 1.000 | 2/14 |
| noise15 synthetic | 0.1238 | 0.0500 | 1.000 | 7/14 |
| noise25 synthetic | 0.1302 | 0.0498 | 0.950 | 7/14 |
| quiet24 digital gain | 0.1318 | 0.0473 | 1.000 | 7/14 |
| quiet48 digital gain | 0.1457 | 0.0598 | 0.950 | 7/14 |
| rate8k | 0.1736 | 0.0697 | 0.950 | 6/14 |
| rate24k | 0.1445 | 0.0527 | 0.950 | 6/14 |
| rate441stereo | 0.1445 | 0.0527 | 0.950 | 6/14 |

Bucket weaknesses remain explicit: code-switch WER `0.2159` / CER `0.2199`, proper-name bucket WER `0.2369` with `63/121` exact proper references, while digits/money/date and quiet-onset buckets were exact on these synthetic rows. Quiet rows are gain-reduced ordinary TTS, not human whisper; fast rows are digital tempo perturbations, not natural human fast speech.

