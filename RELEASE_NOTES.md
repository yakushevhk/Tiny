# Tiny release notes

## Unreleased development snapshot (2026-12-29)

This is not a published release and no installable release asset is claimed yet.

### Implemented and verified on Linux x86_64

- Native Blood desktop application using official `pkg/ui` and `pkg/ui.app.Runner`; no Electron, WebView, HTML UI, or substitute toolkit. `Runner` is used because the official runner exposes the native window handle required for clipboard integration.
- Native Blood CLI for TXT, SRT, WebVTT, and schema-versioned JSON export.
- Thin local Rust sidecar for audio decode, resampling, bounded capture, TinyASR inference, cancellation, and shutdown.
- Fixed upstream TinyASR `en-ru-uk` runtime with SHA256 verification; no training, fine-tuning, quantization, repacking, or weight modification.
- File transcription for WAV/FLAC/MP3/M4A/AAC/OGG/Opus where actually decodable through Symphonia or the controlled ffmpeg fallback. The ffmpeg fallback is argv-only, canonicalizes local paths, uses `-protocol_whitelist file`, closes stdin, caps output, propagates cancellation, and bounds runtime.
- Multi-file queue with cancellation, explicit pending-item reorder/remove, explicit failed-item retry, and monotonic queue-timeline timestamps.
- Live capture pipeline with explicit Start/Pause/Resume/Stop/Cancel and labelled `inject:`/`injectrt:` fixtures. Real microphone hardware remains unverified in the development VM.
- Search, timestamps, black/white themes, keyboard shortcuts, in-window menu, explicit Quit, native clipboard copy actions, and a genuine official single-line editable transcript fallback.
- Optional local-only history, off by default, using a mode-0700 config/history directory, mode-0600 transcript JSON, atomic sibling writes, and symlink rejection.
- Parent-death watchdog preventing orphaned bridge inference processes on Unix.

### Measured highlights on the development Linux VM

- Full FLEURS validation en/ru/uk: 1075/1075 rows valid, WER 7.777%, CER 3.039%, RTF p50 38.73x. These are fixed-pipeline measurements with the pinned upstream model, not cross-paper claims.
- Independent edge heldout after one final pipeline choice: 144 rows, WER 12.750%, CER 7.295%, first/last deletion 0/0.
- Realtime injected desktop+bridge soak: 1805 s audio completed in 1808.9 s wall clock; active process-tree CPU p50/p95 119.46%/150.04%, peak RSS 296,892 KiB, terminal idle CPU 0%. This is software-renderer injected evidence, not microphone evidence.
- Controlled degradation corpus: echo degraded WER by +3.43 pp paired mean; clipping was directionally worse but not decisive at 36 rows; 16 kbps Opus was not worse in this controlled sample.
- Stress: 11/11 pass at the final Linux head.

Exact hardware, commands, raw rows, confidence intervals, and caveats are in `BENCHMARK.md` and `benchmark/results/`.

### Important limitations

- macOS and Windows are not validated or claimed.
- Real microphone permissions, denial, device hot-unplug, and hardware capture are blocked by the VM environment.
- Official Blood v0.0.26 does not yet expose a cross-platform file picker, active file-drop events, a supported high-level multiline editor ownership pattern, or child stdout fd integration suitable for fully event-driven `ui.app` polling; exact details are in `docs/BLOOD_BLOCKERS.md`.
- Full multiline editable transcript remains blocked by the public Blood editor ownership API. The implemented fallback is a genuine official single-line `TextField`; edited text affects Copy all/TXT export, while SRT/VTT/JSON/history remain raw timed data.
- Common Voice 17 is not integrated because current distribution requires separate Mozilla Data Collective access credentials/terms.
- All benchmark numbers are host- and corpus-specific; synthetic TTS results must not be generalized to every microphone, accent, or environment.
