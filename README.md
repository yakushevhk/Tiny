# Tiny

Tiny is an offline desktop speech-transcription application written in [Blood](https://blood-lang.org/) with the official native `pkg/ui`/`pkg/ui.app` packages. It uses the fixed upstream Apache-2.0 [TinyASR](https://github.com/dkaraush/tinyasr) runtime and does not train, fine-tune, quantize, repack, or otherwise modify model weights.

Current status: working Linux proof-of-concept. The Blood UI and Blood CLI both run real file transcription through the pinned `en-ru-uk` TinyASR model. Live mode exists and is tested with a clearly labelled injected-file fixture; it has not been validated against a real microphone on this VM because no microphone device is available.

## Architecture

```text
Blood app / CLI (official pkg/ui + pkg/ui.app Runner, application flow, exports)
        | JSON Lines over stdin/stdout
        v
tiny-bridge (thin Rust sidecar: audio decode, microphone capture, TinyASR runtime)
        |
        v
vendored tinyasr @ c2e03f26442ab2e4b9e14c3919a85eede2f86d84 plus reviewed source-only hotword patches
```

The desktop event loop uses the official `ui.app.Runner` API rather than a custom UI loop or substitute toolkit; `Runner` is part of the same pinned official `pkg/ui.app` package and exposes the native window handle needed for the platform clipboard, unlike the smaller `ui.app.run` convenience helper. The bridge is intentionally a separate local process rather than a broad FFI surface. UI and application flow stay in Blood. The bridge performs only audio container decode, resampling, bounded microphone capture, inference orchestration, and protocol serialization. No speech is sent to a network service; Tiny has no telemetry or cloud mode.

## Toolchain and dependency pins

- Blood compiler/package tag: `v0.0.26` (`toolchain: "0.0.26"` in `package.blood`)
- Official Blood package commit locked in `package.lock`: `5e39bf1df33b6f948a10ad29dc8060682bf0233d`
- TinyASR upstream commit: `c2e03f26442ab2e4b9e14c3919a85eede2f86d84` (`vendor/tinyasr/UPSTREAM.txt`)
- Rust crate versions: `bridge/Cargo.lock`; generated dependency inventory: `SBOM.cyclonedx.json`
- Official Blood release SHA256: Linux x86_64 `48d8559540831112ae35d5699db990eec5176566eee8e3ac29505fd34e62c1e6`, macOS arm64 `d057a989731a975d68da322a5cee546b72dff5a0553ae9a7df0bf3cdbe2bf028`, Windows x86_64 `99ce754484151e748bb0a02d67c5e2889c25ba56f1b1a805a28bc4d96d3f3cbb`.
- wgpu-native pin: `v29.0.1.1`; upstream did not publish a SHA256SUMS file, so CI pins the archives fetched during this audit: Linux x86_64 zip `95a4d90c071005a98d03eab348beaa6b07e16eb00d1dcdb9f8348f75eb97ec5a`, macOS arm64 zip `a5797a37b1adf720bcd5dcffb291edbbd5b7b14be0a3874c28e6393a655a7a3e`.
- Model artifacts are not committed. Download them explicitly:

```bash
python3 scripts/download_models.py --dir models
```

Verified uncompressed runtime hashes:

| asset | uncompressed SHA256 |
|---|---|
| `en-ru-uk.tzf` | `78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69` |
| `silero_vad.onnx` | `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31` |
| `tinypar.tpar` | `0a1d94dd4580a67ba3a38946ff66681e2640bf02e411604410a12b6103896ac9` |

The script also verifies compressed download hashes before decompression.

## Build and test on Linux

Prerequisites: Blood 0.0.26, Clang 16+ (development used Clang 19), Rust stable, `pkg-config`, and the native Linux UI dependencies (`wgpu-native v29`, Wayland/X11/font/Vulkan development libraries). See `docs/SETUP.md` for exact notes and checksums.

```bash
# Rust sidecar
cargo build --release --manifest-path bridge/Cargo.toml
cargo test --manifest-path bridge/Cargo.toml

# Blood checks and native app
export BLOOD_CC=/usr/bin/clang-19 # if clang is not the default
blood check
blood lint
blood test transcript_tests.blood
blood build -o tiny

# protocol smoke: file mode plus injected live fixture (not a microphone)
python3 scripts/bridge_smoke.py --audio /path/to/speech.wav
```

## CLI

```bash
./tiny transcribe input.wav --lang ru --format txt
./tiny transcribe input.flac --lang uk --format srt --out transcript.srt
./tiny transcribe input.mp3 --lang en --format vtt
./tiny transcribe input.ogg --format json --out transcript.json
./tiny transcribe input.wav --hotwords "Nokia,WiFi" --format txt
./tiny transcribe input.wav --dictionary local-phrases.txt --confidence --format json
```

Formats: TXT, SRT, WebVTT, and schema-versioned JSON. Export validates monotonic non-negative word timestamps. Existing explicit CLI output files are not overwritten unless `--overwrite` is passed.

Useful environment variables:

- `TINY_BRIDGE`: path to `tiny-bridge` when it is not at `./bridge/target/release/tiny-bridge`
- `TINY_MODEL_DIR`: model cache directory (default `./models`)
- `TINY_LIVE_DEVICE`: capture device id, or `inject:/path/audio.wav` for a labelled live-input simulation or `injectrt:/path/audio.wav` for realtime-paced injection (still not a microphone); `mock:denied`, `mock:no-device`, `mockdropout:`, and `mockunplug:` are deterministic local regression mocks, not devices

## Desktop app

Run `./tiny` with no CLI arguments. Current implemented controls include File/Live/Agent modes, explicit RU/EN/UK selection, opt-in local dictionary/hotword profiles, an explicitly opt-in fast low-CPU live toggle (lower-latency adaptive partial scheduling with a documented small quality/CPU tradeoff and conservative rollback), optional raw token-logp output, configurable VAD on/off thresholds and bounded silence auto-stop, single- or semicolon-separated multi-file input, sequential file queueing with pending-item reorder/remove and explicit failed-item retry, Start/Pause/Resume/Stop/Cancel, explicit Quit, microphone level/progress, search, black/white theme toggle, keyboard shortcuts (Ctrl+1/2/3 file/live/agent mode, Ctrl+O compact live-status window, Ctrl+Space push-to-talk toggle, Ctrl+Enter start, Ctrl+Shift+Enter review an agent draft, Ctrl+Shift+S confirm an already reviewed draft, Ctrl+U undo draft text, Ctrl+Shift+R re-record, Ctrl+T theme, Ctrl+X TXT export, Ctrl+Q quit), clear, timestamped raw transcript lines, a single-line editable transcript field, Copy paragraph/Copy all native clipboard actions, optional local-only history with delete, and TXT/SRT/VTT/JSON export. Live audio starts only after Start or an explicit push-to-talk press; there is no background microphone use. Agent mode writes only to a local JSONL **mock** agent after two explicit user actions (review, then confirm); it never sends automatically, never performs real actions, and uses no network. Ctrl+O opens a compact **standard native** status window with push-to-talk status/control, not a true OS overlay: official Blood `FloatingPanel`/`OverlayHud` rendered black on the tested Linux X11 fallback, and Linux system-wide hotkeys are upstream stubs; exact evidence is in `docs/BLOOD_BLOCKERS.md`.


## Real Linux UI screenshots

Rendered by the native Blood executable on Linux x86_64; these are not HTML mockups. Live screenshots use the explicitly labelled injected fixture path, not a microphone.

| state | black theme | white theme |
|---|---|---|
| empty file mode | ![file empty dark](docs/screenshots/file-empty-black.png) | ![file empty white](docs/screenshots/file-empty-white.png) |
| completed file transcription | ![file done black](docs/screenshots/file-done-black.png) | ![file done white](docs/screenshots/file-done-white.png) |
| dictionary/fast/logp controls | ![dictionary black](docs/screenshots/dictionary-fast-logp-black.png) | ![dictionary white](docs/screenshots/dictionary-fast-logp-white.png) |

Additional states: [file error](docs/screenshots/file-error-black.png), [file progress with cancel](docs/screenshots/file-progress-black.png), [cancelled file job](docs/screenshots/file-cancelled-black.png), [injected live input running](docs/screenshots/live-injected-running-black.png), [injected live input done](docs/screenshots/live-injected-done-black.png), [keyboard live mode](docs/screenshots/mode-live-keyboard-black.png), [keyboard file mode](docs/screenshots/mode-file-keyboard-black.png), [compact live-status window](docs/screenshots/status-panel-black.png), [live-updating compact status window](docs/screenshots/status-panel-live-black.png), [completed 3-minute injected live run](docs/screenshots/live-injected-current-black.png), [active multi-file queue](docs/screenshots/file-queue-active-black.png), [edited pending queue](docs/screenshots/file-queue-edited-black.png), [cancelled queue](docs/screenshots/file-queue-cancelled-black.png), [symlinked history rejection](docs/screenshots/file-history-symlink-error-black.png), [in-window menu](docs/screenshots/menu-black.png), and [550x500 resize](docs/screenshots/resize-small-white.png).

## Runtime pipeline defaults

The fixed upstream model weights are unchanged. Current measured pipeline defaults are beam 4, file-mode one-second initial polling lookahead, fixed runtime Silero VAD thresholds `0.08/0.04`, no gain normalization, and explicit-hotword context score `3.0` only when the user enables/enters hotwords. Live fast low-CPU mode is opt-in and uses measured adaptive re-decode scheduling/final beam3 without changing weights; evidence and conservative rollback decisions are in `RUNTIME_OPT.md` and `VOICE_AGENT.md`. The evidence for rejected gain/dynamic alternatives is in `BENCHMARK.md` and `docs/UPSTREAM_PATCHES.md`.


## Confidence output

`--confidence` / the Token logp toggle exposes `token_logp`, the raw log-probability of the word's last emitted token. It is a diagnostic decoder score, not calibrated confidence or a probability of correctness. It is omitted at runtime unless explicitly requested; JSON export represents unrequested/unavailable values as `null` due to the current Blood JSON encoder and marks `token_logp_calibrated` false. Do not threshold it as accuracy without a separate calibration study.

## Security and privacy properties

- Offline inference by default.
- Model SHA256 verification happens in the download script and again in the bridge before loading.
- Unknown audio extensions are rejected explicitly.
- Compressed input is capped at 1 GiB and decoded output at 90 minutes in the current bridge.
- Capture queue is bounded; backpressure drops chunks and reports an overflow event instead of growing memory without bound.
- No shell command is constructed from user audio paths; the ffmpeg fallback is argv-only and restricted to the local `file` protocol.
- On Unix the bridge watches parent-process death so a crashed/killed UI does not leave a multi-CPU orphan inference process.
- No speech, transcript content, credentials, or private recordings are uploaded or logged by design. Automatic transcript persistence is off unless the user explicitly enables local history.

## Known gaps and honest platform status

Interactive verification is Linux x86_64 only in this development VM. Do not interpret anything here as Windows validation.

macOS arm64 status: CI uses the documented public-repository arm64 label `macos-26`. The older `macos-15` label repeatedly produced zero-step queued cancellations on 2026-12-30 before any runner/log (runner_id 0), so the workflow moved to the current documented arm64 image rather than claiming or bypassing that capacity problem; when a runner is available, the workflow performs the pinned toolchain install, Rust bridge tests/build, Blood check/lint/test/build, model checksum download, and injected bridge smoke. That is compile/headless injected evidence only: no macOS manual UI, real microphone, audio-device, permission, or performance claim is made until separately verified on hardware.

Current upstream Blood UI gaps affecting Tiny:

1. There is no implemented cross-platform file-open/save-picker API in the official Blood UI package used here. Tiny therefore exposes a genuine native path field rather than substituting Electron/HTML or another UI toolkit.
2. There is no implemented drag-and-drop file API in the official package; `CAP_FILE_DROP` appears reserved but not implemented.
3. True multiline shared-editor integration is still blocked: `Scene.edit_document` is lower-level and the high-level app runner does not expose application-side document commits. A real Linux prototype in this session could mount/render a `SharedDocument`, but click/typing/Ctrl+A did not select or edit it; it was reverted rather than shipping a misleading control. Tiny now provides the maximum honest official-UI fallback: a genuine selectable/editable single-line `TextField` plus the raw timestamped transcript below. Edited text affects Copy all and TXT export; SRT/VTT/JSON/history remain raw timed data. Full multiline editing needs an upstream Blood UI API addition or a documented editor ownership design.
4. True `FloatingPanel`/`OverlayHud` windows render black in the tested Linux X11 fallback, and Linux system-wide hotkey registration is a stub in the pinned official host. Tiny therefore ships a compact standard status window plus local in-window Ctrl shortcuts, with evidence/repro notes in `docs/BLOOD_BLOCKERS.md`.
5. Native arbitrary-text clipboard copy is implemented through the official runner window handle and `ui.engine.host_clipboard_write`. The Linux host backend rejects clipboard writes above 4 MiB, so very large transcripts must be exported instead.

Other current limitations:

- Live pause discards audio while paused and resumes recognition on the same timeline; paused speech is intentionally not transcribed.
- File decode/inference is streaming and bounded, but ffmpeg fallback decoding uses a bounded subprocess time limit (currently 120 seconds); very slow machines may need that limit revisited for maximum-length files.
- Device hot-unplug behavior depends on cpal/OS errors and needs hardware testing; deterministic local `mock:denied`, `mock:no-device`, `mockunplug:`, and `mockdropout:` inputs regression-test the bridge error/done contracts but are not hardware evidence.
- Editable transcript is single-line, not a full multiline editor; paragraph copy uses the search-matching raw transcript line, or the latest raw line when search is empty.
- Theme, mode, explicit language choice, compact-status-window visibility, dictionary/fast/logp booleans, VAD/silence-stop text values, selected dictionary profile name, and the history opt-in boolean persist locally in the user config directory. Dictionary phrase text is written only when the user explicitly clicks Save, under `dictionaries/<profile>.txt` with owner-only permissions. Transcript text and audio paths are not persisted in settings. When the user explicitly enables “Save local history”, completed transcript word JSON files are written under the local config `history/` directory with mode 0600; “Delete history” removes that whole directory. There is no history browsing UI yet. Explicit mock-agent sends are stored locally under `agent/mock-agent.jsonl` with owner-only permissions and capped at 100 records; they are audit fixtures, not real agent execution.
- Real microphone permissions and denial UX need platform-specific hardware testing.

## Release status

See `RELEASE_NOTES.md` for the current unreleased development snapshot, implemented scope, and explicit platform limitations.

## Licensing

Tiny is Apache-2.0. TinyASR runtime code/model attribution and third-party notices are in `NOTICE` and `vendor/tinyasr/LICENSE`. The reverse-engineering notes and diagnostic harness are preserved in `research/tinyasr-reverse/` for reproducibility; large evaluation media are deliberately not committed. The isolated non-neural weights-to-rules research prototype and evidence report are in `research/rules-blood/` (`WEIGHTS_TO_RULES.md`); it is not part of the production transcription path.
