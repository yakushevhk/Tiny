# Upstream TinyASR patch review

Base source: `dkaraush/tinyasr` commit `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`. Model/runtime artifacts are unchanged upstream artifacts. Source-level pipeline patches are listed explicitly here; no weights, quantization, training, or repacking are involved.

## Adopted after independent reproduction

### PR #66 — keep single-token phrases in `set_context_phrases`

Pinned-base reproducer: a synthetic `ContextGraph::from_phrases` test with pieces `["<blk>", "▁okay", ...]` returned `None` for explicit hotword `okay` because the base required at least two BPE tokens. The one-word hotword path was therefore silently inert.

Patch effect: explicit phrases encoding to 1–12 tokens are kept. Raw-context extraction still drops common one-token words. The upstream regression test passes in the vendored tree (`from_phrases_keeps_single_token_hotwords`).

### PR #65 — keep bonus of a phrase inside an abandoned longer one

Pinned-base reproducer: the token-sequence score test from the upstream patch failed before adoption (`0.0` where `2.0` was expected for an abandoned longer match containing a completed shorter phrase). After adoption all seven context tests pass, including `phrase_inside_an_abandoned_longer_one`.

Both patches affect only explicit context/hotword scoring. Rows benchmarked without hotwords do not execute the changed graph-construction path in the bridge.


## Tiny bridge pipeline mitigations (not upstream source patches)

### Incremental file polling minimum initial lookahead

Pinned-base reproducer (`bridge/examples/transcription_poll_repro.rs`) using `fixtures/piper-ru-nokia.wav`:

- feeding all audio before polling: `Ася Морозова сказал, что Nokia работает лучше после обновления.`
- polling after each 512/1600-sample chunk: the short initial word `Ася` is lost
- polling after each 4096-sample or larger chunk, or delaying first poll until roughly 8192 samples, preserves it

This is a chunk-size-dependent host/iterator interaction in upstream file transcription, not a weight problem. Tiny does not patch vendored upstream source for it. The bridge instead bounds the workaround in its own pipeline: it feeds audio incrementally as before, but does not pull `Transcription::next()` until at least 16,000 samples (1 s) have been fed. At EOF it always flushes. The extra buffering is fixed and small; long-file sliding-window behavior is unchanged after that initial second.

### Live event/backpressure hardening

The virtual `alsa:null` device generates zero samples far faster than realtime on this VM. Before rate limiting, it could flood JSON level/overflow events and starve a client that stopped reading; after the fix, a two-second capture/stop test terminates, emits zero transcript commits, and reports bounded throttled level/overflow events. This validates Tiny's host-side bounded queue, not a real microphone and not upstream issue #72.

cpal stream errors are now tied to their active request and end that request with a terminal `done` event after emitting the concrete error. Actual microphone hot-unplug remains hardware-unvalidated in this VM.

## Evaluated but not adopted

### Tiny reverse-pack EOU pause-start experiment

Experiment: `(ws.len(), if eou { b.saturating_sub(12) } else { b }, 0)` in file transcription. It improved some synthetic date buckets but increased dev WER from `0.168631` to `0.171082`; paired candidate-minus-baseline delta `+0.002450`, 95% CI `[+0.000588,+0.004408]`. Alignment-based first/last deletion counts were 56/64 baseline and 57/64 with the patch. It was rolled back.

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
