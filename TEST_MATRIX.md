# Test matrix

Legend: PASS = verified in this Linux VM, PARTIAL = implemented but not sufficiently validated, BLOCKED = environment/upstream limitation, TODO = not implemented yet.

| area | case | status | evidence / blocker |
|---|---|---|---|
| build | Blood `check` | PASS | rc=0 on Linux x86_64 at the current head |
| build | Blood `lint` | PASS | rc=0, zero findings |
| build | Blood native executable | PASS | `blood build` produced a 2.1 MiB Linux executable |
| unit | transcript/export/protocol Blood tests | PASS | `blood test`, 12/12 at current head |
| unit | Rust bridge protocol/resampler tests | PASS | `cargo test --release`, 7/7 at current head |
| bridge | file + injected-live smoke | PASS | `scripts/bridge_smoke.py` with committed synthetic Piper fixture |
| bridge | stress malformed/silence/cancel/repeat/replace/mocks | PASS | final current-head run 28/28, including mock permission/no-device/dropout/hot-unplug, newline replacement, opt-in token-logp, low-CPU cancellation, configurable VAD/silence validation, and test-only inject chunk validation; raw artifact `research/voice-agent/results/bridge-stress-final.json` |
| bridge | orphan inference after parent death | PASS | direct reproducer: bridge processing 30 min Opus terminated within 1 s after parent `kill -9`; normal CLI batch still passes |
| file | Russian WAV transcription | PASS | GUI and CLI transcribe diagnostic/committed fixtures |
| file | Opus-in-Ogg decode | PASS | controlled ffmpeg fallback; benchmark rows transcribe instead of decoder error |
| file | varied rate/channels | PASS synthetic | 44.1 kHz stereo corpus rows decode/transcribe |
| file | unknown extension rejection | PASS | stress explicit `.bin` rejection |
| file | invalid/corrupt/truncated decode | PASS | stress garbage/truncated WAV errors clearly |
| file | cancellation | PASS | stress cancellation passes; GUI cancel on long Opus queue reaches terminal `Cancelled` state |
| file | multi-file queue | PASS manual Linux | three-item queue rendered; pending rows reordered and removed by real clicks; active row locked; cancel verified (`docs/screenshots/file-queue-*.png`) |
| file | retry failed queue item | PASS manual Linux | missing file produced a failed-row Retry control; after the WAV was created externally, a real click on Retry retranscribed it successfully; retry is explicit, never automatic; with two failed files, retrying one preserves the other failed entry instead of clearing it |
| file | drag/drop | BLOCKED | official Blood UI v0.0.26 reserves `CAP_FILE_DROP` but does not implement active drop support; exact details in `docs/BLOOD_BLOCKERS.md` |
| file | file picker | BLOCKED | official Blood UI v0.0.26 has no cross-platform picker API found; native path field used; details in `docs/BLOOD_BLOCKERS.md` |
| export | TXT/SRT/VTT/JSON schema | PASS | CLI JSON verified; exporters unit-tested; UI TXT button clicked and edited TXT content verified on disk |
| export | no unexpected overwrite | PASS manual Linux/CLI | pressing Ctrl+X twice in the UI created `file.txt` then `file.txt.1` without overwriting; CLI requires `--overwrite` |
| export | atomic private local writes | PASS manual Linux | settings and history verified mode 0600; config/history dirs mode 0700; sibling atomic writes; symlinked history dir rejected without writing through it |
| live | injected fixture start/stop/final flush | PASS | smoke/realtime harness; clearly labelled `simulated_input:true` / “not microphone” |
| live | realtime paced injected input | PASS | `injectrt:` used for latency and the desktop+bridge soak; explicitly not microphone |
| live | real microphone capture | BLOCKED | no microphone available in this VM |
| live | permissions/denial | PARTIAL/BLOCKED | deterministic `mock:denied`/`mock:no-device` terminal errors pass in stress; real OS permission prompts require hardware/platform access |
| live | device list/select | PARTIAL | Devices control exercised; virtual ALSA null path tested in stress; real microphone selection unavailable |
| live | hot-unplug | PARTIAL/BLOCKED | deterministic `mockunplug:` error/unplug contract passes in stress; real hardware removal remains untested |
| live | bounded queue/backpressure | PASS virtual/injected | bounded `sync_channel(64)` plus overflow event; virtual ALSA null forced overflow/drops in stress, not microphone hardware |
| live | pause/resume | PASS injected/virtual, hardware-untested | injected pause drop validated; paused audio intentionally discarded |
| live | fast low-CPU opt-in | PASS injected/PARTIAL hardware | upstream `low_cpu` scheduling/beam budget is off by default; paired realtime-injected WER/latency/CPU evidence in `RUNTIME_OPT.md`; adaptive realtime cadence evidence in `VOICE_AGENT.md`; real microphone remains blocked |
| live | configurable VAD/silence auto-stop | PASS injected | VAD on/off fields and bounded silence-stop validation pass in stress; invalid values rejected before capture startup; real mic behavior remains hardware-blocked |
| live | optional raw token logp | PASS protocol | opt-in bridge field only; default omitted; stress asserts present-when-requested/absent-by-default; documented as uncalibrated diagnostic, not confidence |
| UI | native Blood rendered window | PASS | real Linux window screenshots, no HTML/Electron substitute |
| UI | native close and explicit Quit | PASS manual Linux | actual decorated-window close exited UI with no bridge process; explicit Quit button also exited and persisted settings |
| UI | black/white themes | PASS | real native screenshots committed for empty/completed states in both themes |
| UI | accessibility contrast | PASS calculated | primary text contrast 21.0:1 in both themes; secondary muted text 9.36:1 black / 9.29:1 white; error text 9.25:1 black / 9.69:1 white |
| UI | resize small/large and HiDPI | PASS/BLOCKED | real native large-window screenshots and `docs/screenshots/resize-small-white.png` (550x500) verified; controls remained usable/wrapped without a frozen layout; no HiDPI display is available in this VM |
| UI | timestamps in transcript | PASS | commit lines prefixed with `[hh:mm:ss.mmm]`; visible in committed screenshots |
| UI | keyboard shortcuts and search | PASS/PARTIAL | Ctrl+Enter started file transcription, Ctrl+1/Ctrl+2 switched File/Live modes, Ctrl+O opened/closed the compact status window, Ctrl+X exported TXT twice with unique suffixes, Ctrl+T theme and Ctrl+Q quit verified; pointer click matrix covered file/live/theme/cancel/export/quit; search typed manually and counted matches; exhaustive key-focus traversal remains partial |
| UI | editable/selectable transcript | PARTIAL | genuine official single-line TextField manually edited in Linux UI; full multiline editor remains blocked by Blood editor ownership API |
| UI | clipboard copy paragraph/all | PASS manual Linux | official Runner host clipboard write pasted into external Chrome address bar; paragraph selection logic unit-tested |
| UI | in-window menu | PASS manual Linux | real click on Menu opened official `ui.kit.menu`; Switch theme action executed and menu closed; screenshot `docs/screenshots/menu-black.png` |
| UI | compact live status panel | PASS/PARTIAL | real second native window renders status/level/partial text and PTT control; it is `WindowKind.Standard` because official `FloatingPanel`/`OverlayHud` render black on this Linux X11 fallback; system-wide hotkeys are Linux-host stubs, so Ctrl+O/Ctrl+Space are in-window only |
| UI | voice-to-agent explicit-send flow | PASS injected/mock | Agent mode Ctrl+3, PTT press/release, live partials, edit/re-record/undo, review then confirm; one local mock-agent JSONL record only after explicit confirm; review alone/no automatic send verified; screenshots `voice-agent-*.png`; not a real agent/network action |
| UI | local history opt-in/delete | PASS manual Linux | opt-in saved mode-0600 JSON in mode-0700 dir; Delete removed history; symlinked history dir produced “Could not save local history” and did not write through; deleting the symlink did not delete target canary |
| UI | local dictionary profiles | PASS manual Linux/unit | real clicks typed dictionary text, enabled dictionary/fast/logp, saved owner-only `dictionaries/default.txt`, then changed text and restored it with Load; validation tests cover 32-phrase/12-token/profile-path limits; screenshots `docs/screenshots/dictionary-*.png` |
| privacy | silence hallucination | PASS fixture | digital silence produced zero words in stress/fixed-VAD probes |
| privacy | white-noise hallucination | PASS fixture | synthetic white noise produced zero words in stress/fixed-VAD probes |
| security | model checksum validation | PASS | valid load + corrupt hash rejection in stress |
| security | no shell injection | PASS/PARTIAL | decode paths passed as argv without shell; ffmpeg fallback canonicalizes local paths and uses `-protocol_whitelist file`; static review, no fuzz corpus yet |
| reliability | accelerated memory growth, ~60 min audio | PASS stress | two sequential ~30 min Opus files in one bridge: end RSS 83,848 KiB, peak 99,480 KiB, no runaway growth |
| reliability | adaptive 30 min realtime bridge soak | PASS injected | 1804.9667 s audio in 1806.2500 s wall, zero overflow/drop events, CPU 799.44 CPU-s, interval CPU p50/p95 43.80/51.18%, peak RSS 98,648 KiB; raw `research/voice-agent/results/soak30-final.json`; not microphone evidence |
| reliability | realtime wall-clock desktop+bridge soak | PASS | 30 min realtime `injectrt:` completed: 1805 s audio in 1808.9 s wall; active process-tree CPU p50/p95 119.46/150.04%, peak RSS 296,892 KiB, terminal idle CPU 0%; raw `benchmark/results/desktop-soak-realtime30-results.json`; not microphone evidence |
| benchmark | initial 900-row synthetic corpus | PASS | 720-row dev split and 180-row heldout measured; artifacts committed |
| benchmark | independent edge corpus | PASS | 576 rows: 432 dev for selection, 144 heldout once after final choice; artifacts committed |
| benchmark | natural FLEURS validation full en/ru/uk split | PASS | 1075/1075 rows valid, CC-BY-SA-4.0 local cache, artifacts committed; Common Voice 17 blocked by separate Mozilla Data Collective access/terms; not integrated |
| benchmark | paired quality/latency CIs | PASS | fixed-VAD file/live, gain rejection, hotword score, and quiet-onset comparisons committed under `benchmark/results/compare-edge-*.json` |
| benchmark | controlled degradation corpus | PASS | 144 rows (36 base x clean/clip/echo/Opus16k) measured with paired CIs; echo degrades WER, Opus16k not worse in this controlled sample; artifacts `degradation-*` and `compare-degradation-*` |
| benchmark | reproducible Russian rapid/quiet/noise/rate robustness corpus | PASS synthetic | 178 rows (110 dev speech, 66 heldout speech, 2 non-speech), exact manifest/provenance/checksums committed; human rapid speech and human whisper explicitly not claimed |
| benchmark | opt-in dictionary paired dev/heldout | PASS synthetic | dev 218 rows plus final untouched edge heldout 144 rows; entity recall improved with zero false-positive entities and no non-speech insertion; raw artifacts `research/runtime-opt/results/dictionary-*-paired.json` |
| benchmark | adaptive realtime n=110 latency/quality | PASS injected | paired trimmed realtime fixtures: WER delta -0.206 pp CI95 [-0.708,+0.270] pp, final-after-input p95 0.411→0.295 s, TTFP-onset p95 0.520→0.316 s; strict-stable p95 target missed; raw artifacts `research/voice-agent/results/`; not microphone evidence |
| benchmark | fast low-CPU paired live latency/CPU | PASS injected | n=10 paired realtime-injected rows text-identical/WER unchanged, CPU-seconds -44.0%, post-input final p95 -23%; 305.827 s low-CPU realtime soak zero overflow; not microphone evidence; raw artifacts `research/runtime-opt/results/live-*` |
| benchmark | realtime negative controls | PASS synthetic | adaptive beam3 realtime silence/white/pink/brown noise 100/100 valid, all hypotheses empty, WER 0, zero overflow; raw `research/voice-agent/results/nonspeech-live/` |
| benchmark | human relative-fast public Russian subset | PASS limited | 24 locally available CC-BY-SA-4.0 FLEURS validation rows selected by rough speaking rate; live adaptive WER 0.051152, strict stable onset p95 0.937 s; only relative-fast within FLEURS, not exceptionally-fast-labelled speech; no redistribution |
| benchmark | local streaming reference comparison | PASS limited | only local `vosk-model-small-ru-0.22` available; same screening rows show lower accuracy/slower TTFP but faster EOF finalization; not broader ASR claim |
| benchmark | owner-shape upstream fast14 reproduction | PASS synthetic | unmodified upstream pinned commit measured locally; file 27.10x on digital fast14 fixture, realtime final tail ~0.211-0.231 s; not owner clip/not natural fast speech; raw `research/upstream-bench/results/` |
| benchmark | word-timed onset/end latency | PASS limited | 24 isolated-word-gap synthetic rows, exact constructed boundaries; approximate normalized visibility metrics, high WER, not continuous speech; raw `wordtimed-*` |
| benchmark | injected delivery chunk sweep | PASS screening | 40/80/100/160/320 ms harness delivery granularity WER-identical on n=20; does not change trained 320 ms streaming encoder chunks |
| research | weights-to-rules prototype | PARTIAL negative | pure Blood parser/audio/FFT/cepstrum/segmentation/DTW/rejection/streaming scaffold, 23/23 tests, Russian recognition coverage 0%; exact global equivalence not guaranteed; raw `research/rules-blood/evaluation.json` |
| platform | Linux x86_64 | PASS/PARTIAL | development VM only; real microphone impossible here |
| platform | macOS arm64 | PARTIAL | hosted CI compile, Rust tests/build, Blood check/lint/test/build, checksum download, and injected bridge smoke can pass when runner capacity is available; no manual UI, real microphone, audio-device, permission, or performance verification is claimed |
| platform | Windows x86_64 | TODO | not claimed |

## Final Linux verification notes

- `blood check`: pass.
- `blood lint`: pass with zero findings.
- `blood test`: 12/12 pass.
- `blood build`: pass.
- `cargo fmt --check`: pass for bridge-owned sources.
- `cargo test --release`: 7/7 pass.
- `cargo clippy --release -- -D warnings`: pass with zero warnings.
- `scripts/bridge_stress.py`: 28/28 pass at current exact bridge hash `1eef08de78a2bf37767eb7261c99315c4c351ceef89becf80fa1cec0e0db1f6e`, including VAD/silence-stop validation and invalid test-only inject-chunk rejection.
- Realtime soak: 30 minutes of realtime injected input completed without UI freeze; active aggregate CPU p50 was 119.46% of one logical core and terminal idle CPU was 0%. This is software-renderer injected evidence, not hardware/microphone evidence.
- Voice-to-agent UI: final rebuilt Blood executable launched in both themes; Ctrl+3 Agent mode, Ctrl+Space PTT, Ctrl+Shift+Enter review, Ctrl+Shift+S confirm, Ctrl+U undo, re-record, compact Ctrl+O window, explicit Quit cleanup verified. Screenshots are `docs/screenshots/voice-agent-*.png`.
- Native close/quit: actual decorated-window close and explicit Quit both exited the UI; no `tiny-bridge` process remained. `xdotool windowclose` is not treated as evidence because it can destroy the X11 client window without reproducing the real WM close path.
- Keyboard/export: Ctrl+Enter started a real file transcription; pressing Ctrl+Enter again during active recognition was rejected visibly (`A recognition job is already active`) instead of corrupting queue state. Ctrl+X wrote TXT and a second Ctrl+X wrote a unique `.txt.1` sibling without overwriting. Temporary export artifacts were removed.
- Queue: three real files were queued (`30 min Opus` plus two WAVs); row 3 was moved above row 2, row 2 was removed, and the active long row was cancelled. Failed missing-file retry was manually retranscribed after creating the file externally. Duplicate identical missing paths now remain independent skipped rows/retry entries, and retrying one failed path preserves the other failure entry. Multi-file word timestamps are offset onto one monotonic queue timeline; a two-file JSON export was verified monotonic. Screenshots are committed.
- Resize: a real 550x500 window rendered without freezing; large 2000x1450 screenshots are committed. HiDPI remains untested because no HiDPI display exists in the VM.
- Runtime-opt native UI: final rebuilt Blood executable launched on Linux; dictionary/fast/logp controls rendered in both themes, and explicit Quit exited without a bridge process. Final screenshots are `docs/screenshots/dictionary-fast-logp-black.png` and `docs/screenshots/dictionary-fast-logp-white.png`.
- History/security: an isolated `XDG_CONFIG_HOME` run verified `tiny/` and `history/` mode 0700 plus `settings.txt` and transcript JSON mode 0600. A symlinked `history` directory was rejected visibly, no transcript was written through it, and Delete removed only the symlink while `/tmp/tiny-hist-target/canary.txt` survived.
