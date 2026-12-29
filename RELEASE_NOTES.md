# Tiny 0.1.0-dev release notes

Status: Linux x86_64 development proof-of-concept, not a macOS/Windows release.

## What works

- Native Blood desktop application using official `pkg/ui`/`ui.app.run`; no Electron, WebView, HTML UI, or substitute toolkit.
- Native Blood CLI: `tiny transcribe INPUT --format txt|srt|vtt|json`.
- Offline pinned TinyASR `en-ru-uk` inference through the local Rust sidecar; model hashes verified before load.
- File transcription for WAV/FLAC/MP3/M4A/AAC/OGG/Opus where actually decodable through Symphonia or the controlled ffmpeg fallback.
- Streaming file decode/inference, explicit cancellation, sequential semicolon-separated multi-file queue in the UI, timestamped transcript lines, search count, hotwords, black/white themes, and keyboard shortcuts.
- Injected-fixture live pipeline with explicit `simulated_input`/UI label, partial/final events, level meter, pause/resume/stop/cancel, bounded capture queue, and EOF flush. Real microphone hardware is untested in the development VM.
- TXT, SRT, WebVTT, and schema-versioned JSON exports with monotonic timestamp validation and overwrite protection.
- 900-row synthetic benchmark generator, fixed dev/heldout split, paired bootstrap comparison, stress harness, long-form memory measurement, CycloneDX-style SBOM, LICENSE/NOTICE/attribution, screenshots, CI.

## Important limitations

- Only Linux x86_64 is validated here. Do not treat this as a macOS or Windows claim.
- No real microphone permission/denial/hot-unplug validation: the VM has no microphone hardware.
- Official Blood v0.0.26 does not expose a cross-platform file picker or implemented drag/drop API; Tiny uses a native path field instead of substituting another UI toolkit.
- Full multiline editable transcript and app-level arbitrary clipboard copy are blocked by the current public Blood UI API design; the transcript is visible/searchable/exportable but not yet a full editor surface.
- Settings are ephemeral; opt-in local history/delete is not implemented yet.
- Benchmark numbers are synthetic Piper speech, not natural-human-speech quality claims.

See `BENCHMARK.md`, `TEST_MATRIX.md`, and `docs/UPSTREAM_PATCHES.md` before interpreting quality or upstream-patch status.
