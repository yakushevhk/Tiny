# Upstream TinyASR patch review

Base source: `dkaraush/tinyasr` commit `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`. Model/runtime artifacts are unchanged upstream artifacts. Source-level pipeline patches are listed explicitly here; no weights, quantization, training, or repacking are involved.

## Adopted after independent reproduction

### PR #66 — keep single-token phrases in `set_context_phrases`

Pinned-base reproducer: a synthetic `ContextGraph::from_phrases` test with pieces `["<blk>", "▁okay", ...]` returned `None` for explicit hotword `okay` because the base required at least two BPE tokens. The one-word hotword path was therefore silently inert.

Patch effect: explicit phrases encoding to 1–12 tokens are kept. Raw-context extraction still drops common one-token words. The upstream regression test passes in the vendored tree (`from_phrases_keeps_single_token_hotwords`).

### PR #65 — keep bonus of a phrase inside an abandoned longer one

Pinned-base reproducer: the token-sequence score test from the upstream patch failed before adoption (`0.0` where `2.0` was expected for an abandoned longer match containing a completed shorter phrase). After adoption all seven context tests pass, including `phrase_inside_an_abandoned_longer_one`.

Both patches affect only explicit context/hotword scoring. Rows benchmarked without hotwords do not execute the changed graph-construction path in the bridge.

Hotword score selection was measured on an independent dev subset containing 54 hotword rows plus 162 connected/digits/code-switch control rows, using fixed VAD `0.08/0.04`. Context score `3.0` reduced subset WER from `0.218355` to `0.144078` (paired delta `-0.074278`, 95% CI `[-0.093356,-0.056268]`). All 54 hotword rows improved or stayed same; none worsened. Control-row total WER was unchanged, target false-positive rows in controls were zero, and exact target counts improved substantially (for example `FIC West` 1/54 → 46/54, `Ася Морозова` 15/36 → 36/36, `WiFi` 0/54 → 33/54). Scores `1.0`, `1.5`, and `2.0` were monotonically weaker on this corpus and also had zero target false positives. Score `3.0` is therefore the current default for explicit per-session hotwords; rows without hotwords do not execute the boost path.


## Tiny bridge pipeline mitigations (not upstream source patches)

### Incremental file polling minimum initial lookahead

Pinned-base reproducer (`bridge/examples/transcription_poll_repro.rs`) using `fixtures/piper-ru-nokia.wav`:

- feeding all audio before polling: `Ася Морозова сказал, что Nokia работает лучше после обновления.`
- polling after each 512/1600-sample chunk: the short initial word `Ася` is lost
- polling after each 4096-sample or larger chunk, or delaying first poll until roughly 8192 samples, preserves it

This is a chunk-size-dependent host/iterator interaction in upstream file transcription, not a weight problem. Tiny does not patch vendored upstream source for it. The bridge instead bounds the workaround in its own pipeline: it feeds audio incrementally as before, but does not pull `Transcription::next()` until at least 16,000 samples (1 s) have been fed. At EOF it always flushes. The extra buffering is fixed and small; long-file sliding-window behavior is unchanged after that initial second.

The file/live distinction was checked on nine matched realtime-injected quiet-onset rows (clean, `-24 dB`, and `-48 dB` gain-reduced synthetic speech). Baseline live streaming produced zero first-word deletions even without the file polling mitigation, including the `-48 dB` rows, while baseline file mode lost the first words in the matched Ukrainian `-48 dB` row. Live output was identical with VAD `0.08/0.04`; mean final-after-input latency changed by about `-0.052 s` in a paired comparison (CI crosses zero). Therefore the 1 s lookahead is intentionally file-mode-only and is not applied as a blanket live latency penalty.

### Amplitude-sensitive VAD hysteresis evaluation

An independent synthetic edge corpus (quiet gain-reduced speech explicitly **not** labelled whisper, fast conversational speech, connected speech, tongue twisters, pauses/breaths, synthetic white noise, code-switch, digits/money, and hotwords) was used for dev comparison. On 432 dev rows, fixed upstream thresholds (`0.5/0.35`) gave WER `0.138578`; lowering thresholds to `0.08/0.04` gave WER `0.133273` (paired candidate-minus-baseline delta `-0.005305`, 95% CI approximately `[-0.009385,-0.001451]`), removed the one measured first-word deletion, and produced zero commits on separate 3 s silence/white-noise probes. realtime injected-live output was identical to the amplitude-gated dynamic variant on the measured rows, with no first-word deletions and no meaningful latency penalty.

An amplitude-gated dynamic variant was also implemented and measured: chunks with peak below `0.05` use `0.10/0.06`, while other chunks use the configured base thresholds. On dev it reached WER `0.133505`, essentially tied with fixed `0.08/0.04` (`0.133273`), and realtime injected-live output was identical to fixed `0.08/0.04` on the measured rows. However the dynamic rule produced one severe clean fast-speech digit segmentation regression not seen with fixed `0.08/0.04`. Tiny therefore uses fixed runtime thresholds `0.08/0.04`; the dynamic implementation remains opt-in experimental code, not the default.

### VAD-gated bounded gain experiment

A bounded gain experiment used the standalone Silero VAD to amplify only low-level speech-like input, with gain capped at 32x and peak capped below full scale. It fixed one quiet `-48 dBFS`-style onset row, but overall dev WER moved from `0.138578` to `0.140219` (candidate-minus-baseline `+0.001641`, CI crossing zero), with 37 rows worse versus 23 better and a clear fast-speech regression bucket. It can also clamp peaks by construction. The experiment remains available only as an explicit benchmark/bridge option and is off in the application; it is rejected as a quality improvement.

### Live event/backpressure hardening

The virtual `alsa:null` device generates zero samples far faster than realtime on this VM. Before rate limiting, it could flood JSON level/overflow events and starve a client that stopped reading; after the fix, a two-second capture/stop test terminates, emits zero transcript commits, and reports bounded throttled level/overflow events. This validates Tiny's host-side bounded queue, not a real microphone and not upstream issue #72.

cpal stream errors are now tied to their active request and end that request with a terminal `done` event after emitting the concrete error. Actual microphone hot-unplug remains hardware-unvalidated in this VM.

## Evaluated but not adopted

### Tiny reverse-pack EOU pause-start experiment

Experiment: `(ws.len(), if eou { b.saturating_sub(12) } else { b }, 0)` in file transcription. It improved some synthetic date buckets but increased dev WER from `0.168631` to `0.171082`; paired candidate-minus-baseline delta `+0.002450`, 95% CI `[+0.000588,+0.004408]`. Alignment-based first/last deletion counts were 56/0 baseline and 57/0 with the patch after correcting the percent inverse-text-normalization false positive. It was rolled back.

### PR #33 — very short live word written late

Could not reproduce on the pinned `en-ru-uk` model with `fixtures/piper-ru-nokia.wav` injected as live input: the final live commit was `Ася Морозова сказал, что Nokia работает лучше после обновления.`, including the short first word. Not adopted blindly. This does not disprove the upstream issue on other audio/models.

### PR #34 — skip re-decoding silent tails

Could not reproduce the motivating silence hallucination on the pinned `en-ru-uk` model: a 3 s digital-silence injected live input completed with zero commits. File-mode silence and white-noise stress also produce zero words. Not adopted blindly.

### PR #54 — preserve first word after live sentence cuts

This is live-session logic, not the file-mode EOU segmentation behavior tested by the reverse-pack experiment. No independent failing live reproducer has been isolated in this VM yet; not adopted blindly.

### PR #32 — optional live hold for dictated numbers

This is a new opt-in live API/feature rather than a minimal bugfix. It may be useful for a future explicit digit-dictation control, but Tiny has no UX yet that can switch hold mode responsibly. Not adopted.

### PR #77 / issue #72 — overdue live redecode on slow devices

The motivating slow-device memory growth requires a device/backend slow enough for live decode to fall behind. This VM decodes injected short input at or above realtime, so the failure mode was not reproduced. Tiny independently bounds the capture queue and reports overflow, but no claim is made that upstream issue #72 is fixed.

## Patch provenance

The upstream pull-request diffs were downloaded read-only for review. They were not merged wholesale; each adopted patch was applied only after a pinned-base reproducer failed and the corresponding focused regression test passed. External issue/PR text is treated as untrusted input, consistent with the upstream repository guidance.

### Low-CPU live scheduling experiments

Tiny evaluates runtime-only live scheduling in the vendored source; no weights or architecture are changed. The currently retained terminal stream-flush skip is narrower than the earlier “finish caching” idea: in this pinned live path, tokens returned by terminal `stream.finish()` are never consumed before the conservative final full-context re-decode runs, so low-CPU mode skips only that dead streaming-tail compute. Normal mode still performs the upstream flush. An n=80 paired injected-live screening run showed 79/80 identical hypotheses, WER delta `+0.000781` (`+0.078` pp, CI95 `[0.0,0.002344]`), mean final-after-input `-0.0262 s` (`-10.6%`), and p95 `0.327 -> 0.308 s`. The terminal skip is retained as part of the verified low-CPU baseline; the newer adaptive cadence/final-beam decision is documented in `VOICE_AGENT.md`.

A broader finish-reuse experiment that skipped more final computation was rejected: n=80 paired WER moved `0.144725 -> 0.150655` (`+0.593` pp, CI95 `[+0.00192,+0.01082]` as WER fractions in the raw artifact) and final p95 worsened. It is not present.

Beam-width Pareto experiments are rollbackable runtime options, not weight changes. Greedy final-pass beam (`final_beam=1`) reduced mean finalization latency in small screens but showed a small quality regression (`+0.433` pp in the earlier n=10 paired screen and `+1.814` pp with a wide CI in a 10-row trimmed fast-cadence screen). Final beam `2` was nearly quality-neutral in screening (`-0.055` pp mean delta, 8/10 identical rows) but the n=110 adaptive gate left a small quality uncertainty. Final beam `3` was therefore measured and selected: paired WER delta `-0.206` pp with CI95 `[-0.708,+0.270]` pp, digits unchanged, final p95 `0.411 -> 0.295` s. It is the current fast-mode default; final beam `4` remains conservative rollback. Mid-sentence `live_beam=2/4` did not improve WER or stable-word latency and worsened TTFP because re-decodes cost more; those overrides remain available only as explicit experiments and are not fast-mode defaults.

Cadence/onset experiments are also runtime-only display/scheduling controls. The fixed streaming encoder remains 320 ms step/450 ms first window. Lowering the full-context re-decode onset/cadence to 80 ms dramatically improved TTFP in small trimmed-input screens without changing final hypotheses there, but it increases re-decode frequency; the n=110 paired CPU/quality gate in `VOICE_AGENT.md` decides adoption. Twice-confirmed `stable_partials` reduced visible flicker at the cost of too much latency. `hide_stream_tail` was paired on the same five trimmed rows: final hypotheses were identical, but strict stable-word latency did not materially improve, so it remains an explicit experiment rather than a fast-mode default.

Two adjacent upstream ideas were evaluated and rejected in this round:

- extending discarded `stream.finish()` tail tokens into `stoks` (part of upstream PR #34) changed 14/110 file-dev hypotheses, increased dev WER `0.147309 -> 0.148739`, and had three clearly worse rows versus one better row, so it was not adopted. This does not disprove the upstream silence-hallucination fix on its original corpus/model; it means the patch was not a justified Tiny quality change on this pinned corpus.
- thread-pool cutoff/granularity/spin tuning from the previous runtime round produced identical output hashes but insufficient CPU gain with worse wall latency, so it remains rolled back.
