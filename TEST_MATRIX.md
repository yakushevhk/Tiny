# Test matrix

Legend: PASS = verified in this Linux VM, PARTIAL = implemented but not sufficiently validated, BLOCKED = environment/upstream limitation, TODO = not implemented yet.

| area | case | status | evidence / blocker |
|---|---|---|---|
| build | Blood `check` | PASS | rc=0 on Linux x86_64 at the current head |
| build | Blood `lint` | PASS | rc=0, zero findings |
| build | Blood native executable | PASS | `blood build` produced a 2.0 MiB Linux executable |
| unit | transcript/export/protocol Blood tests | PASS | `blood test`, 6/6 |
| unit | Rust bridge protocol/gain-bound tests | PASS | `cargo test --release`, 4/4 |
| bridge | file + injected-live smoke | PASS | `scripts/bridge_smoke.py` with committed synthetic Piper fixture |
| bridge | stress malformed/silence/cancel/repeat | PASS | final fixed-VAD run 11/11; raw artifact `benchmark/results/bridge-stress-final-vad08.json` |
| bridge | orphan inference after parent death | PASS | direct reproducer: bridge processing 30 min Opus terminated within 1 s after parent `kill -9`; normal CLI batch still passes |
| file | Russian WAV transcription | PASS | GUI and CLI transcribe diagnostic/committed fixtures |
| file | Opus-in-Ogg decode | PASS | controlled ffmpeg fallback; benchmark rows transcribe instead of decoder error |
| file | varied rate/channels | PASS synthetic | 44.1 kHz stereo corpus rows decode/transcribe |
| file | unknown extension rejection | PASS | stress explicit `.bin` rejection |
| file | invalid/corrupt/truncated decode | PASS | stress garbage/truncated WAV errors clearly |
| file | cancellation | PASS | stress cancellation passes; GUI cancel on long Opus queue reaches terminal `Cancelled` state |
| file | multi-file queue | PASS manual Linux | three-item queue rendered; pending rows reordered and removed by real clicks; active row locked; cancel verified (`docs/screenshots/file-queue-*.png`) |
| file | retry failed queue item | PARTIAL | explicit Retry control implemented and compile-tested; useful retry-after-external-fix workflow not yet manually proven |
| file | drag/drop | BLOCKED | official Blood UI v0.0.26 reserves `CAP_FILE_DROP` but does not implement active drop support; exact details in `docs/BLOOD_BLOCKERS.md` |
| file | file picker | BLOCKED | official Blood UI v0.0.26 has no cross-platform picker API found; native path field used; details in `docs/BLOOD_BLOCKERS.md` |
| export | TXT/SRT/VTT/JSON schema | PASS | CLI JSON verified; exporters unit-tested; UI TXT button clicked and edited TXT content verified on disk |
| export | no unexpected overwrite | PASS manual/PARTIAL automated | UI writes unique suffixed files; CLI requires `--overwrite`; broad automated overwrite matrix still pending |
| export | atomic private local writes | PASS manual Linux | settings and history verified mode 0600; config/history dirs mode 0700; sibling atomic writes; symlinked history dir rejected without writing through it |
| live | injected fixture start/stop/final flush | PASS | smoke/realtime harness; clearly labelled `simulated_input:true` / “not microphone” |
| live | realtime paced injected input | PASS | `injectrt:` used for latency and the desktop+bridge soak; explicitly not microphone |
| live | real microphone capture | BLOCKED | no microphone available in this VM |
| live | permissions/denial | BLOCKED | requires real OS microphone hardware/permission state |
| live | device list/select | PARTIAL | Devices control exercised; virtual ALSA null path tested in stress; real microphone selection unavailable |
| live | hot-unplug | BLOCKED | requires hardware |
| live | bounded queue/backpressure | PASS virtual/injected | bounded `sync_channel(64)` plus overflow event; virtual ALSA null forced overflow/drops in stress, not microphone hardware |
| live | pause/resume | PASS injected/virtual, hardware-untested | injected pause drop validated; paused audio intentionally discarded |
| UI | native Blood rendered window | PASS | real Linux window screenshots, no HTML/Electron substitute |
| UI | native close and explicit Quit | PASS manual Linux | actual decorated-window close exited UI with no bridge process; explicit Quit button also exited and persisted settings |
| UI | black/white themes | PASS | real native screenshots committed for empty/completed states in both themes |
| UI | timestamps in transcript | PASS | commit lines prefixed with `[hh:mm:ss.mmm]`; visible in committed screenshots |
| UI | keyboard shortcuts and search | PARTIAL | Ctrl+Enter/Ctrl+T/Ctrl+X/Ctrl+Q compile; pointer click matrix covered file/live/theme/cancel/export/quit; search typed manually and counted matches |
| UI | editable/selectable transcript | PARTIAL | genuine official single-line TextField manually edited in Linux UI; full multiline editor remains blocked by Blood editor ownership API |
| UI | clipboard copy paragraph/all | PASS manual Linux | official Runner host clipboard write pasted into external Chrome address bar; paragraph selection logic unit-tested |
| UI | local history opt-in/delete | PASS manual Linux | opt-in saved mode-0600 JSON in mode-0700 dir; Delete removed history; symlinked history dir produced “Could not save local history” and did not write through; deleting the symlink did not delete target canary |
| privacy | silence hallucination | PASS fixture | digital silence produced zero words in stress/fixed-VAD probes |
| privacy | white-noise hallucination | PASS fixture | synthetic white noise produced zero words in stress/fixed-VAD probes |
| security | model checksum validation | PASS | valid load + corrupt hash rejection in stress |
| security | no shell injection | PASS/PARTIAL | decode paths passed as argv without shell; static review, no fuzz corpus yet |
| reliability | accelerated memory growth, ~60 min audio | PASS stress | two sequential ~30 min Opus files in one bridge: end RSS 83,848 KiB, peak 99,480 KiB, no runaway growth |
| reliability | realtime wall-clock desktop+bridge soak | IN PROGRESS | 30 min realtime `injectrt:` soak running at documentation time; final artifact pending |
| benchmark | initial 900-row synthetic corpus | PASS | 720-row dev split and 180-row heldout measured; artifacts committed |
| benchmark | independent edge corpus | PASS | 576 rows: 432 dev for selection, 144 heldout once after final choice; artifacts committed |
| benchmark | natural FLEURS validation full en/ru/uk split | PASS | 1075/1075 rows valid, CC-BY-SA-4.0 local cache, artifacts committed; Common Voice still TODO |
| benchmark | paired quality/latency CIs | PASS | fixed-VAD file/live, gain rejection, hotword score, and quiet-onset comparisons committed under `benchmark/results/compare-edge-*.json` |
| platform | Linux x86_64 | PASS/PARTIAL | development VM only; real microphone impossible here |
| platform | macOS arm64 | TODO | not claimed; CI runner cancellation under diagnosis |
| platform | Windows x86_64 | TODO | not claimed |

## Final Linux verification notes

- `blood check`: pass.
- `blood lint`: pass with zero findings.
- `blood test`: 6/6 pass.
- `blood build`: pass.
- `cargo fmt --check`: pass for bridge-owned sources.
- `cargo test --release`: 4/4 pass.
- `scripts/bridge_stress.py`: 11/11 pass with fixed VAD `0.08/0.04` and context score `3.0` for the unrelated-hotword negative test.
- Native close/quit: actual decorated-window close and explicit Quit both exited the UI; no `tiny-bridge` process remained. `xdotool windowclose` is not treated as evidence because it can destroy the X11 client window without reproducing the real WM close path.
- Queue: three real files were queued (`30 min Opus` plus two WAVs); row 3 was moved above row 2, row 2 was removed, and the active long row was cancelled. Screenshots are committed.
- History/security: an isolated `XDG_CONFIG_HOME` run verified `tiny/` and `history/` mode 0700 plus `settings.txt` and transcript JSON mode 0600. A symlinked `history` directory was rejected visibly, no transcript was written through it, and Delete removed only the symlink while `/tmp/tiny-hist-target/canary.txt` survived.
