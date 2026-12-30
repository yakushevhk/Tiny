# Fast realtime Russian ASR research notes

Status: active research/evidence document. It separates measurements from theory and does
not claim real microphone, macOS manual GUI, human whisper, or “world fastest” performance.

## Owner-supplied Mac reference point

The owner reported the following upstream Rust release-bench numbers from an overloaded
local Mac. These are **owner-supplied**, not independently reproduced bit-for-bit here;
the original clip was not shared:

- 13.96 s exceptionally fast Russian speech;
- file mode: 90 ms (154.7× realtime);
- unpaced low-CPU streaming: 633 ms (22× realtime);
- realtime-paced 100 ms chunks: total 14.079 s, per-push compute p50 0.6 ms,
  p95 47.9 ms, max 86.5 ms, 20 partials, about 120 ms after final audio;
- normal beam4 accelerated stream 1.848 s, p95 60.2 ms, max 84.2 ms;
- beam8 2.689 s, p95 92.4 ms, max 122.2 ms and worse text;
- these are not per-word latency or WER measurements.

The local reproduction uses public/synthetic authorized audio generated in this session,
not the owner clip. Exact commands and raw JSON live in `research/upstream-bench/`.

## Architectural facts relevant to latency

Measured/source facts:

1. The streaming encoder artifact uses chunk 16: 32 feature frames (320 ms) per step and
   45 feature frames (450 ms) per window. Arbitrarily smaller encoder chunks would change
   trained streaming semantics/cache alignment and are not claimed supported.
2. Tiny bridge currently re-chunks captured/injected audio into 512-sample (32 ms)
   inference pushes. A test-only `inject_chunk_ms` control changes delivery granularity,
   not the model encoder chunk size.
3. Live full-context re-decoding recomputes the current open sentence. The full-context
   encoder is non-causal, so prefix caching inside an open sentence is not a drop-in
   correct optimization. Left context is reset after committed/frozen sentence boundaries.
4. Upstream low-CPU mode originally waited about 640 ms between periodic full-context
   re-decodes. Tiny's opt-in fast path now uses an 80 ms onset/initial cadence, adaptive
   backoff to 640 ms after 800 ms of detected voice, and final beam3; conservative rollback
   remains explicit.
5. Strict first-stable-word latency is acoustic/evidence limited for some inputs. A correct
   final first word is sometimes not stable until roughly 500 ms of speech has been observed;
   hiding corrections would make the display look stable without improving recognition.
6. End-of-turn/punctuation finalization is sentence-level. Word-level commit latency cannot
   be inferred from final file timestamps alone.

## Transferability of independent Whisper/Blood lessons

Not automatically transferable:

- FP16/ANE encoder improvements are hardware/backend-specific; TinyASR here is an
  integer quantized CPU Rust runtime and this x86 VM has AVX2/FMA but no AVX512/VNNI.
- MLX CPU+GPU concurrency results do not imply anything about Tiny's CPU integer kernels.
- Endpoint shaving that raised WER in Whisper remains a negative result consistent with
  Tiny's evidence limit: endpointing must not be optimized by deleting acoustic evidence.

Potentially transferable but requiring Tiny-specific proof:

- persistent reusable input/compression buffers;
- fewer allocations/copies around `compress()` and session audio windows;
- adaptive redecode cadence based on local agreement/stability rather than fixed time;
- batching joiner/decoder work only where numerical behavior and streaming semantics are unchanged;
- memory-bandwidth/cache-layout optimization of integer GEMM, subject to paired CPU/WER gates.

## Allocation/copy inspection

Source-level inspection found small copies in the bridge live path: injected/realtime PCM is collected
out of a accumulation `Vec` per 32 ms inference push, and gain-off input is copied
into `shaped` before `session.push`. These are bounded small copies, not the dominant cost; the
larger upstream runtime cost remains integer GEMM/dequantization and full-context re-decode. A
prototype removal of those bridge copies was reverted before benchmarking because it would have
invalidated the already-running exact-binary soak without evidence of meaningful benefit. It remains
a prioritized microbenchmark experiment, not an unproven performance claim.

## Tiny-specific optimization evidence matrix

| idea | status in this round | evidence/decision |
|---|---|---|
| streaming encoder cache | already present, unchanged | upstream `Embed`/cache carry-over is architectural; no rewrite attempted |
| full-context incremental prefix cache inside open sentence | rejected as not drop-in correct | full-context encoder is non-causal and redecodes the open sentence with left context |
| thread-pool cutoff/granularity/spin tuning | measured negative and rolled back | output hashes identical, but interleaved best config only `~9.4%` mean CPU reduction with `+10.1%` mean wall time; target not met |
| thread count sweep | keep 4-thread baseline | 8 threads had small wall gain but much higher CPU/RSS in prior file sweep; realtime target is not throughput-only |
| persistent bridge input buffers | identified but not adopted yet | copies are small; a prototype patch was reverted because it would invalidate exact-binary soak before proving benefit |
| fused layer kernels/SIMD changes | not claimed | existing AVX2 kernels already dominate; no unverified NEON/AVX512/VNNI claim on this AVX2-only host |
| quantization/repacking/prefill/codec | out of scope | owner forbids weight quantization/repacking/architecture edits |
| adaptive cadence/final beam | adopted with explicit rollback | paired n=110 WER noninferior by CI, TTFP/final improve, CPU rises; strict-stable p95 target remains missed |

## Symbolic rules prototype

`research/rules-blood/` is isolated R&D. It currently has a pure Blood TZF parser, deterministic PCM16 WAV/energy/zero-crossing extraction, explicit Taylor sin/cos/log arithmetic, radix-2 Fourier power, mel-filterbank/DCT MFCC-style cepstral features, energy/ZCR segmentation, DTW template matching with distance/margin rejection, exact linear joiner inequality evaluation, and a finite-lexicon isolated/streaming synthetic-tone scaffold with
25/25 Blood tests. Exact local parse evidence for the pinned artifact: TZF3, 805 tensors,
382 integer tensors, 63,260,574 logical values, 3,104 pieces, 66 numeric settings and 4
text settings. Offline joiner analysis extracted the exact linear argmax rule form for
Russian output rows, but those rules require a neural encoder/decoder hidden vector and
therefore are not yet a non-neural recognizer. Russian word recognition coverage remains 0%; the synthetic tone test is only infrastructure evidence, not speech quality evidence.

## Upstream local fast14 reproduction

Measured on this Linux x86_64 VM with unmodified upstream pinned `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`
and the synthetic 13.96 s digital-fast input (not the owner clip, not natural fast human speech):
file beam4 `0.515 s` / RTF `27.10x`; unpaced lowCPU beam4 `2.091 s`, finish-after-audio `0.195 s`,
per-push compute p50/p95/max `0.345/78.434/102.053 ms`; unpaced normal beam4 `6.071 s`,
p95 `174.433 ms`; beam8 `7.835 s`, p95 `341.382 ms`, with visibly worse text. Realtime-paced
lowCPU beam4 total stayed `14.17-14.19 s` across delivery chunks 40/80/100/160/320 ms;
finish-after-audio stayed `0.211-0.231 s`. This measures per-push compute/final tail, not
word onset/stable latency. Raw JSON and exact commands are in `research/upstream-bench/`.

## Word-timed latency corpus

Measured on 24 locally synthesized isolated-word-gap rows (16 dev/8 heldout; normal and digital fast140,
exact constructed word boundaries, not natural continuous/coarticulated speech). Coverage is limited:
77/286 words had no first visible normalized-token match and 112/286 no stable visible match because
ASR errors/token splits are counted as missing, never as zero latency. Overall approximate visibility:
onset-to-first-visible p50/p95 `0.624/1.542 s`; word-end-to-first-visible `0.149/1.032 s`;
word-end-to-stable-visible `0.181/1.111 s`; word-end-to-final-wall `3.068/6.997 s`. Negative
latencies are retained because the decoder can anticipate/hallucinate words before their acoustic
end. Digital fast140 worsened end-to-stable-visible p95 to `1.882 s` vs `0.722 s` for isolated100.
Mean WER on this unnatural isolated-word corpus was high (`0.294`), so these are latency-shape
measurements, not general quality evidence.

Exact per-word **stable-commit** latency is structurally unavailable in the pinned runtime: words
inside an open sentence are re-decoded/revisable and are not committed individually; commits occur
at sentence/frozen boundaries. Therefore `end_to_final_wall` is reported as a tail/finalization
bound, not claimed as per-word stable commit.

## Injected delivery chunk sweep

Screening n=20 stratified realtime-injected rows with adaptive beam3: WER was identical
(`0.163333`) for test-harness delivery chunks 40/80/100/160/320 ms, with zero overflow rows.
TTFP-after-onset p50 stayed `0.133-0.135 s` and p95 `0.242-0.284 s`; strict stable onset p95
stayed `0.499-0.507 s`. Final-after-input p95 varied `0.256-0.411 s` without a clean monotonic
conclusion at this small n. This sweep changes only harness delivery granularity: the bridge
still re-chunks audio into 32 ms inference pushes and the trained streaming encoder cadence
remains 320 ms. Raw summary: `chunk-sweep-summary.json`.

## Adaptive warmup screening

Screening n=20, same WER (`0.163333`) and zero overflow for all rows:

| warmup before 640ms backoff | CPU integral | TTFP onset p50/p95 | strict stable onset p50/p95 | final after input p50/p95 | partials mean |
|---:|---:|---:|---:|---:|---:|
| 200ms | 47.40 CPU-s | 0.134/0.242 s | 0.512/0.813 s | 0.197/0.283 s | 15.45 |
| 400ms | 54.49 CPU-s | 0.133/0.242 s | 0.242/1.085 s | 0.210/0.353 s | 17.45 |
| 800ms (selected) | 58.52 CPU-s | 0.134/0.258 s | 0.268/0.500 s | 0.194/0.352 s | 20.20 |

Decision: keep warmup800. Shorter warmup is a real CPU/display-revision tradeoff, not a free win:
it reduces later full-context refreshes but makes strict stable-word visibility worse in the tail,
especially p95. Screening is not adoption evidence by itself; nevertheless it explains why warmup200/400
were not promoted to a full n=110 run when the owner's priority is stable word latency.

## Stable-prefix display screening

Screening n=20 compared normal open partials, twice-confirmed stable prefixes, and stable prefixes
with hidden stream tail. WER/final recognition was unchanged (`0.163333`) because this is only
transient presentation filtering. Stable display reduced visible revision rate substantially
(`644.6` to about `286-293` edits/audio-minute) but delayed first visible/stable text: TTFP-onset
p50/p95 `0.134/0.258 s` open became about `0.320/0.578 s` stable/hidetail, and strict stable onset
p95 also became `0.578 s` vs `0.500 s` open. Decision: do not enable stable/hidden-tail display by
default; it is a UX calmness tradeoff, not a latency or accuracy improvement. It remains an explicit
runtime experiment.

## Core paired n=110 result

Realtime-paced trimmed synthetic Russian command fixtures, n=110, four threads, low-CPU paired
baseline/candidate. Candidate is adaptive onset80/refresh80, warmup800 then backoff640, final beam3.

| metric | baseline | candidate | gate/result |
|---|---:|---:|---|
| WER mean | 0.149259 | 0.147195 | delta `-0.206 pp`, CI95 `[-0.708,+0.270] pp`: noninferior within +0.5 pp |
| CER mean | 0.058821 | 0.058024 | no regression signal |
| digit content accuracy | 0.968182 | 0.968182 | unchanged on 55 paired digit rows |
| proper exact | 64/154 | 63/154 | small paired regression signal, CI includes zero |
| TTFP after onset p50/p95 | 0.487/0.520 s | 0.131/0.316 s | p95 `-39.3%`: target passes by >=25% reduction, not absolute <=250ms |
| strict stable first word after onset p50/p95 | 0.488/0.537 s | 0.224/0.508 s | mean improves `-47.7%`, but p95 only `-5.6%`: stable target fails |
| final after input EOF p50/p95 | 0.263/0.411 s | 0.208/0.295 s | p95 `-28.4%`: target passes by >=25% reduction, not absolute <=200ms |
| CPU integral | 267.07 CPU-s | 294.56 CPU-s | `+10.3%`: CPU reduction target fails |
| peak RSS | 152,080 KiB | 142,884 KiB | no RSS regression |
| overflow rows | 0 | 0 | pass |

Strict stable means the final first word survives every later non-empty partial; missing values are
never treated as zero latency. TTFP can be unstable/wrong and is not treated as stable recognition.
The selected candidate is therefore a real speed improvement with a measurable CPU/revision cost,
not a completed solution to stable-word p95.

## Measured vs theory vs negative results

Measured positive:

- adaptive beam3 improves TTFP/final latency with WER noninferiority on paired n=110;
- 30-minute realtime injected exact-binary adaptive soak completed 1804.9667s audio in 1806.2500s,
  zero overflow/audio-drop events, CPU interval p50/p95/max 43.80/51.18/61.66%, peak RSS 98,648 KiB;
- 100/100 realtime silence/noise controls produced empty hypotheses and zero overflow;
- licensed human relative-fast FLEURS subset confirms good WER (`0.051` live/file) but stable-word
  p95 remains high (`0.937 s`);
- local Vosk small reference is slower to first partial and much less accurate on the same screening
  fixtures, though it finalizes faster after EOF; no larger/local Zipformer/GigaAM/whisper streaming
  model was available for comparison.

Measured negative/rejected:

- strict stable p95 target remains missed (`0.508 s` candidate vs `0.537 s` baseline);
- CPU reduction target is missed (`+10.3%`);
- stable/hidden-tail display halves visible revisions but delays first/stable text, so it is not a
  latency improvement and is not default;
- warmup200/400 reduce CPU but worsen strict-stable tails, so warmup800 stays;
- thread-pool tuning and higher thread counts did not meet paired CPU/wall/accuracy gates;
- endpoint shaving remains unjustified because deleting acoustic evidence risks exactly the stable
  accuracy being optimized.

Theory/inference, not measurement:

- the remaining stable-word tail is likely acoustic/model-evidence limited: correct first words often
  are not repeatable until about 500ms of evidence;
- full-context open-sentence redecode is the main latency/CPU tradeoff; encoder streaming cadence is
  fixed by the artifact and was not rewritten;
- memory bandwidth/cache layout may matter, but no SIMD/fused-kernel claim is made without paired
  measurements on the target.

## Prioritized next experiments

1. Build a larger licensed human fast-speech Russian corpus with genuine speaking-rate labels and
   controlled consent/licensing; current FLEURS subset is only relative-fast within validation.
2. Measure confidence/agreement features offline before any adoption: whether full-context/stream
   overlap agreement or token_logp can predict eventual stability without hiding needed corrections.
3. Microbenchmark persistent compression/input buffers and allocation reuse alone, then adopt only
   if CPU improves without latency/numeric regression; do not invalidate a long soak with unmeasured
   edits again.
4. Investigate sentence-boundary-aware adaptive cadence: fast refresh at new sentence onset, backoff
   within long monologues, and immediate refresh after correction/uncertainty rather than fixed time.
5. Profile integer GEMM memory bandwidth/cache blocking on exact target hardware; compare ARM only
   on an authorized runner, never extrapolating from this x86 VM.
6. Continue Rules-Blood independently: implement external MFCC parity/non-16k parameterization, licensed broad
   Russian template induction, only then measure
   coverage/false accepts/WER/latency. Current Russian word recognition coverage is 0%; exact
   global equivalence is not guaranteed. The existing synthetic tone finite-lexicon test is only
   infrastructure evidence.

## Exact reproduction entry points

- core voice gate: `research/voice-agent/scripts/run_voice_agent_eval.sh` (extended sweeps with `RUN_EXTENDED=1`);
- upstream unmodified fast14 benchmark command: `research/upstream-bench/README.md`;
- word-timed corpus: `research/voice-agent/scripts/generate_word_timed_corpus.py` and
  `analyze_word_timed_latency.py`;
- chunk/warmup/display sweeps: `run_chunk_sweep.sh`, `run_warmup_screen.sh`, `run_stable_display_screen.sh`;
- raw results: `research/voice-agent/results/` and `research/upstream-bench/results/`;
- symbolic prototype: `research/rules-blood/README.md` and `evaluation.json`.
