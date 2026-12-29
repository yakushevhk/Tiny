# Tiny bridge protocol and ownership contract

`tiny-bridge` is a local child process owned by the Blood application. It speaks one UTF-8 JSON object per line on stdin/stdout. It is not a network service and does not expose a shell or filesystem mutation API.

## Commands

- `load`: verify and load `model`, `vad`, optional `para`; optional expected SHA256 values; bounded `threads` (`0` means bridge default 4, maximum 32).
- `devices`: enumerate input devices without opening capture.
- `file`: decode/transcribe one local file (`request` id). Cancellation uses `cancel`.
- `live_start`: start capture (`default`, device id, or test-only `inject:<path>`). `live_pause`, `live_resume`, `live_stop`, `cancel` control the active request.
- `shutdown`: cancel/stop active work and terminate.

## Events

`ready`, `loaded`, `devices`, `started`, `level`, `partial`, `commit`, `replace`, `eou`, `overflow`, `progress`, `done`, `error`, `shutdown`.

`started.simulated_input` is true only for `inject:` fixtures. Such runs are never represented as genuine microphone validation.

## Safety contract

- stdin/stdout JSON-lines IPC isolates memory-safe Blood UI from native audio/runtime details.
- Model/VAD/tinypar bytes are SHA256-checked before `tinyasr` sees them when expected hashes are provided.
- Unknown audio extensions are rejected before decoding.
- Compressed input limit: 1 GiB. Decoded output limit: 90 minutes.
- The microphone queue is bounded to 64 chunks. If inference falls behind, chunks are dropped and `overflow` events report the count; memory does not grow without bound.
- Every request id is registered before worker start. `cancel` is cooperative and checked during decode, inference, live capture, flush, and finish paths.
- `shutdown` is explicit. At application exit the Blood side sends cancel+shutdown and closes/reaps the child; failure falls back to aborting the process tree.
- Rust worker ownership: capture producers are stopped before final flush; injected producer threads are joined; file/live workers unregister jobs before exit.

## Bridge implementation notes

The vendored TinyASR tree is pristine upstream at `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`. Pipeline experiments from the reverse-engineering harness are not applied to the vendored baseline.
