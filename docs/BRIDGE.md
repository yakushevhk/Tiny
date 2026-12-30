# Tiny bridge protocol and ownership contract

`tiny-bridge` is a local child process owned by the Blood application. It speaks one UTF-8 JSON object per line on stdin/stdout. It is not a network service and does not expose a shell or filesystem mutation API.

## Commands

- `load`: verify and load `model`, `vad`, optional `para`; optional expected SHA256 values; bounded `threads` (`0` means bridge default 4, maximum 32).
- `devices`: enumerate input devices without opening capture.
- `file`: decode/transcribe one local file (`request` id). Optional `include_confidence` exposes raw per-word `token_logp`. Cancellation uses `cancel`.
- `live_start`: start capture (`default`, device id, or test-only `inject:<path>` or realtime-paced `injectrt:<path>`). Optional `low_cpu` enables Tiny's opt-in fast realtime mode (upstream low-CPU scheduling plus the measured bridge defaults below); optional `include_confidence` exposes raw per-word `token_logp`. Optional `vad_on`/`vad_off` set bounded live VAD probabilities independently of the loaded model defaults, and optional `silence_stop_ms` (`0` or `500..=10000`) enables local standalone-VAD silence auto-stop after speech. Invalid values are rejected before capture/producer startup. `live_pause`, `live_resume`, `live_stop`, `cancel` control the active request.
  - Latency/quality rollback knobs are JSON-protocol fields, all optional: `redecode_onset_ms` (`0` or `40..=320`), `redecode_refresh_ms` (`0` or `80..=640`), `redecode_backoff_ms` (`0` or `80..=640`), `redecode_warmup_ms` (`0` or `200..=2000`), `live_beam` (`0` or `1..=16`), `final_beam` (`0` or `1..=16`), `stable_partials` (boolean), and `hide_stream_tail` (boolean). They do not change model weights or streaming encoder chunks.
  - In bridge low-CPU mode, zero-valued knobs currently select the measured fast defaults `redecode_onset_ms=80`, `redecode_refresh_ms=80`, `redecode_backoff_ms=640`, `redecode_warmup_ms=800`, `final_beam=3`, upstream mid-sentence live beam, and unfiltered partials. Explicit rollback to the prior low-CPU behavior is `redecode_onset_ms=200`, `redecode_refresh_ms=640`, `redecode_backoff_ms=0`, `final_beam=4`, `live_beam=0`, `stable_partials=false`. Normal (`low_cpu=false`) mode remains upstream-conservative.
- `shutdown`: cancel/stop active work and terminate.

## Events

`ready`, `loaded`, `devices`, `started`, `level`, `partial`, `commit`, `replace`, `eou`, `overflow`, `progress`, `done`, `error`, `shutdown`.

`started.simulated_input` is true only for `inject:`/`injectrt:` fixtures. Such runs are never represented as genuine microphone validation. `done.stop_reason` is optional machine-readable termination metadata; `silence` means the bounded local standalone-VAD auto-stop fired, while ordinary explicit/end-of-input completion omits the field. `token_logp` is a raw diagnostic decoder score for the word-final token, not calibrated confidence; it is omitted unless explicitly requested.

## Safety contract

- stdin/stdout JSON-lines IPC isolates memory-safe Blood UI from native audio/runtime details.
- Model/VAD/tinypar bytes are SHA256-checked before `tinyasr` sees them when expected hashes are provided.
- Unknown audio extensions are rejected before decoding.
- Compressed input limit: 1 GiB. Decoded output limit: 90 minutes.
- The microphone queue is bounded to 64 chunks. If inference falls behind, chunks are dropped and `overflow` events report the count; memory does not grow without bound. Level and overflow events are rate-limited so a malformed/non-realtime virtual device cannot flood the client.
- Every request id is registered before worker start. `cancel` is cooperative and checked during decode, inference, live capture, flush, and finish paths.
- `shutdown` is explicit. At application exit the Blood side sends cancel+shutdown and closes/reaps the child; failure falls back to aborting the process tree.
- Rust worker ownership: capture producers are stopped before final flush; injected producer threads are joined; file/live workers unregister jobs before exit.

## Bridge implementation notes

File audio is decoded and fed to upstream `tinyasr::Transcription` incrementally; decoded audio is not materialized as one large buffer. The first iterator pull is delayed until one second of audio has been fed because a pinned reproducer shows chunk-size-dependent loss of very short initial words when polling tiny chunks too early; see `docs/UPSTREAM_PATCHES.md`. Symphonia handles supported codecs directly. Opus and other containers unsupported by the pinned Symphonia build use a controlled local ffmpeg subprocess fallback: argv array without shell interpolation, stdin closed, stdout streamed in bounded chunks, decoded-output cap enforced, stderr bounded by ffmpeg error mode, and cancellation/kill paths explicit.

The vendored TinyASR base is `c2e03f26442ab2e4b9e14c3919a85eede2f86d84` plus the reviewed source-only hotword/context patches documented in `docs/UPSTREAM_PATCHES.md`. The reverse-pack EOU segmentation experiment was benchmarked and rolled back; model weights and runtime packages remain unchanged.

## Low-CPU live scheduling changes

The vendored runtime includes a reviewed low-CPU-only terminal stream-flush skip: in this pinned live path the tokens returned by terminal `stream.finish()` are never consumed before the conservative final full-context re-decode runs, so that dead streaming-tail compute is skipped only in opt-in low-CPU mode. Normal mode still performs the upstream flush. This is runtime scheduling, not a model-weight or architecture change.

Separately, the bridge's opt-in low-CPU fast mode uses runtime-only re-decode onset/cadence/final-beam settings listed above. `stable_partials=true` is an additional opt-in experiment that displays only the longest prefix confirmed by two consecutive full-context re-decodes; final recognition is unchanged. `hide_stream_tail=true` hides only the incremental streaming tail while keeping full-context open words. `redecode_backoff_ms`/`redecode_warmup_ms` are adaptive-cadence experiments: fast re-decodes are limited to the initial voiced warmup, then the larger bounded cadence applies. Screening found stable/hidden-tail display reduces visible revisions but delays first/stable text, so neither is the fast-mode default. Adaptive backoff640 after warmup800 is the selected fast-mode default; warmup200/400 were rejected for worse strict-stable tails despite lower CPU. Exact paired evidence and rejection/acceptance rationale are in `VOICE_AGENT.md` and `research/voice-agent/results/`.


`inject_chunk_ms` is a test-only injected-audio delivery granularity control (`0`=100 ms, valid explicit `20..=640`); it is ignored for real capture devices and does not change the trained streaming encoder chunk.
