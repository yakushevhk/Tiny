# Tiny 0.1.0-dev release notes

Status: Linux x86_64 development proof-of-concept, not a macOS/Windows release.

## What works

- Native Blood desktop application using official `pkg/ui` and `pkg/ui.app.Runner`; no Electron, WebView, HTML UI, or substitute toolkit. `Runner` is used instead of the smaller `ui.app.run` helper because the official runner exposes the native window handle required for clipboard integration.
- Native Blood CLI: `tiny transcribe INPUT --format txt|srt|vtt|json`.
- Offline pinned TinyASR `en-ru-uk` inference through the local Rust sidecar; model hashes verified before load.
- File transcription for WAV/FLAC/MP3/M4A/AAC/OGG/Opus where actually decodable through Symphonia or the controlled ffmpeg fallback.
- Streaming file decode/inference, explicit cancellation, sequential semicolon-separated multi-file queue in the UI, timestamped transcript lines, search count, hotwords, black/white themes, and keyboard shortcuts.
- Injected-fixture live pipeline with explicit `simulated_input`/UI label, partial/final events, level meter, pause/resume/stop/cancel, bounded capture queue, and EOF flush. Real microphone hardware is untested in the development VM.
- TXT, SRT, WebVTT, and schema-versioned JSON exports with monotonic timestamp validation and overwrite protection. Genuine native Copy paragraph/Copy all clipboard actions. Selectable/editable single-line transcript field with the raw timed transcript preserved below. Optional local-only history is off by default, saves completed transcript JSON only after explicit opt-in, and has a delete-history control.
- 900-row synthetic benchmark generator, fixed dev/heldout split, paired bootstrap comparison, stress harness, long-form memory measurement, CycloneDX-style SBOM, LICENSE/NOTICE/attribution, screenshots, CI.


## Benchmark highlights on the development Linux VM

- Full FLEURS validation en/ru/uk: 1075/1075 rows valid, WER 0.077770, CER 0.030389, RTF p50 38.73x. These are fixed-pipeline measurements with the pinned upstream model, not cross-paper claims.
- Synthetic heldout after the streaming onset fix: 180/180 rows valid, WER 0.141217, CER 0.082781, timestamp violations 0.
- Injected-live harness (not a microphone): TTFP p50 0.44s class, final p50 about 2.5s class on 36 varied synthetic rows; exact current raw JSON is in `benchmark/results/`.

## Important limitations

- Only Linux x86_64 is validated here. Do not treat this as a macOS or Windows claim.
- No real microphone permission/denial/hot-unplug validation: the VM has no microphone hardware.
- Official Blood v0.0.26 does not expose a cross-platform file picker or implemented drag/drop API; Tiny uses a native path field instead of substituting another UI toolkit.
- Full multiline editable transcript remains blocked by the current public Blood UI editor ownership API. The implemented fallback is a genuine official single-line `TextField`; edited text affects Copy all/TXT export, while SRT/VTT/JSON/history remain raw timed data. Native clipboard writes above the Linux backend 4 MiB limit are rejected with export guidance.
- Theme/mode/language/history-opt-in settings persist locally. History can be saved/deleted locally, but there is no history browsing UI yet.
- Benchmarks include synthetic Piper speech and the full public FLEURS validation split for en/ru/uk; they are still not a promise for every microphone/accent/environment.

See `BENCHMARK.md`, `TEST_MATRIX.md`, and `docs/UPSTREAM_PATCHES.md` before interpreting quality or upstream-patch status.
