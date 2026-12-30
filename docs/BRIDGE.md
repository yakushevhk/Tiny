# Tiny bridge protocol and ownership contract

`tiny-bridge` is a local child process owned by the Blood application. It speaks one UTF-8 JSON object per line on stdin/stdout. It is not a network service and does not expose a shell or filesystem mutation API.

## Commands

- `load`: verify and load `model`, `vad`, optional `para`; optional expected SHA256 values; bounded `threads` (`0` means bridge default 4, maximum 32).
- `devices`: enumerate input devices without opening capture.
- `file`: decode/transcribe one local file (`request` id). Optional `include_confidence` exposes raw per-word `token_logp`. Cancellation uses `cancel`.
- `live_start`: start capture (`default`, device id, or test-only `inject:<path>` or realtime-paced `injectrt:<path>`). Optional `low_cpu` enables the upstream low-CPU scheduling/beam-budget mode; optional `include_confidence` exposes raw per-word `token_logp`. `live_pause`, `live_resume`, `live_stop`, `cancel` control the active request.
- `shutdown`: cancel/stop active work and terminate.

## Events

`ready`, `loaded`, `devices`, `started`, `level`, `partial`, `commit`, `replace`, `eou`, `overflow`, `progress`, `done`, `error`, `shutdown`.

`started.simulated_input` is true only for `inject:`/`injectrt:` fixtures. Such runs are never represented as genuine microphone validation. `token_logp` is a raw diagnostic decoder score for the word-final token, not calibrated confidence; it is omitted unless explicitly requested.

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
