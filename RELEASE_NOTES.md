# Tiny release notes

## Unreleased development snapshot (2026-12-30)

This is not a published release and no installable release asset is claimed yet.

### Implemented and verified on Linux x86_64

- Native Blood desktop application using official `pkg/ui` and `pkg/ui.app.Runner`; no Electron, WebView, HTML UI, or substitute toolkit. `Runner` is used because the official runner exposes the native window handle required for clipboard integration.
- Native Blood CLI for TXT, SRT, WebVTT, and schema-versioned JSON export.
- Thin local Rust sidecar for audio decode, resampling, bounded capture, TinyASR inference, cancellation, and shutdown.
- Fixed upstream TinyASR `en-ru-uk` runtime with SHA256 verification; no training, fine-tuning, quantization, repacking, or weight modification.
- File transcription for WAV/FLAC/MP3/M4A/AAC/OGG/Opus where actually decodable through Symphonia or the controlled ffmpeg fallback. The ffmpeg fallback is argv-only, canonicalizes local paths, uses `-protocol_whitelist file`, closes stdin, caps output, propagates cancellation, and bounds runtime.
- Multi-file queue with cancellation, explicit pending-item reorder/remove, explicit failed-item retry, and monotonic queue-timeline timestamps.
- Live capture pipeline with explicit Start/Pause/Resume/Stop/Cancel and labelled `inject:`/`injectrt:` fixtures. Real microphone hardware remains unverified in the development VM.
- Search, timestamps, black/white themes, keyboard shortcuts (including Ctrl+1/Ctrl+2/Ctrl+3 mode switching, Ctrl+O compact status panel, and local Ctrl+Space push-to-talk), in-window menu, explicit Quit, native clipboard copy actions, and a genuine official single-line editable transcript fallback. The compact panel is a standard native window fallback, not a true OS overlay; system-wide hotkeys are not claimed.
- Native voice-to-agent draft flow: live partials, edit/re-record/undo, review then confirm, and explicit local mock-agent JSONL audit writes only. There is no automatic send, network action, or real agent integration.
- Configurable live VAD on/off thresholds and bounded silence auto-stop, plus opt-in adaptive low-CPU realtime scheduling with conservative rollback knobs. Fixed upstream weights remain unchanged.
- Optional local-only history, off by default, using a mode-0700 config/history directory, mode-0600 transcript JSON, atomic sibling writes, and symlink rejection.
- Parent-death watchdog preventing orphaned bridge inference processes on Unix.

### Measured highlights on the development Linux VM

- Full FLEURS validation en/ru/uk: 1075/1075 rows valid, WER 7.777%, CER 3.039%, RTF p50 38.73x. These are fixed-pipeline measurements with the pinned upstream model, not cross-paper claims.
- Independent edge heldout after one final pipeline choice: 144 rows, WER 12.750%, CER 7.295%, first/last deletion 0/0.
- Realtime injected desktop+bridge soak: 1805 s audio completed in 1808.9 s wall clock; active process-tree CPU p50/p95 119.46%/150.04%, peak RSS 296,892 KiB, terminal idle CPU 0%. This is software-renderer injected evidence, not microphone evidence.
- Current-head dense-speech spot check: 180.5 s realtime injected audio completed in 180.7 s wall clock with compact panel open; process-tree CPU p50/p95 138.97%/201.49%, peak RSS 327,264 KiB, terminal cleanup verified. This dense continuous-speech short-window measurement is not directly comparable to the 30-minute mixed workload and is not microphone or hardware evidence.
- Controlled degradation corpus: echo degraded WER by +3.43 pp paired mean; clipping was directionally worse but not decisive at 36 rows; 16 kbps Opus was not worse in this controlled sample.
- Reproducible Russian synthetic robustness corpus: 110 dev rows WER 14.731% and 66 heldout speech rows WER 23.072%, with two non-speech controls separately empty/WER 0; first-word deletion 0 in both file splits, long silence/white noise produced no hallucinated text. Rapid rows are digital tempo perturbations and quiet rows are gain-reduced synthetic speech, not human rapid speech or whisper.
- Realtime injected robustness latency: dev TTFP p50/p95 0.836/1.104 s; heldout speech TTFP p50/p95 0.631/0.772 s. Not microphone evidence.
- Current voice-agent realtime milestone: paired n=110 adaptive beam3 WER delta -0.206 pp CI95 [-0.708,+0.270] pp; TTFP-onset p95 0.520→0.316 s; final-after-input p95 0.411→0.295 s; strict stable-word p95 target remains missed; CPU rises 10.3%. Exact limits are in `VOICE_AGENT.md` and `FAST_REALTIME_RU.md`.
- Thirty-minute exact-binary adaptive realtime injected soak: 1804.9667 s audio in 1806.25 s, zero overflow/drop events, interval CPU p50/p95/max 43.80/51.18/61.66%, peak RSS 98,648 KiB; not microphone evidence.
- One hundred realtime silence/noise controls produced 100 empty hypotheses and zero overflow. A limited public-license human relative-fast FLEURS subset had live WER 5.115% but stable-word p95 0.937 s.
- Stress: 28/28 pass at the current Linux head, including VAD/silence-stop validation, mock permission/no-device/dropout/hot-unplug, newline replacement, cancellation, and invalid injected-chunk rejection.

Exact hardware, commands, raw rows, confidence intervals, and caveats are in `BENCHMARK.md`, `VOICE_AGENT.md`, `FAST_REALTIME_RU.md`, `benchmark/results/`, and `research/voice-agent/results/`.

### Important limitations

- macOS arm64 hosted CI can compile/test/smoke the pinned source, but manual UI, real microphone, audio-device, permission, and performance behavior are not validated or claimed. Windows is not validated or claimed.
- Real microphone permissions, denial, device hot-unplug, and hardware capture remain blocked by the VM environment; deterministic local mocks are regression tests, not hardware evidence.
- Official Blood v0.0.26 does not yet expose a cross-platform file picker, active file-drop events, a supported high-level multiline editor ownership pattern, or child stdout fd integration suitable for fully event-driven `ui.app` polling; exact details are in `docs/BLOOD_BLOCKERS.md`.
- Full multiline editable transcript remains blocked by the public Blood editor ownership API. The implemented fallback is a genuine official single-line `TextField`; edited text affects Copy all/TXT export, while SRT/VTT/JSON/history remain raw timed data.
- No licensed/consented human whisper corpus is available, so human whisper benchmarking is blocked rather than simulated as gain-reduced ordinary speech.
- Common Voice 17 is not integrated because current distribution requires separate Mozilla Data Collective access credentials/terms.
- All benchmark numbers are host- and corpus-specific; synthetic TTS results must not be generalized to every microphone, accent, or environment.
