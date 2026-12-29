# Test matrix

Legend: PASS = verified in this Linux VM, PARTIAL = implemented but not sufficiently validated, BLOCKED = environment/upstream limitation, TODO = not implemented yet.

| area | case | status | evidence / blocker |
|---|---|---|---|
| build | Blood `check` | PASS | rc=0 on Linux x86_64 after queue/shortcut/timestamp edits |
| build | Blood `lint` | PASS | rc=0, zero findings |
| build | Blood native executable | PASS | `blood build -o /tmp/tiny-testbuild` produced a 2.0 MiB Linux executable |
| unit | transcript/export/protocol Blood tests | PASS | `blood test transcript_tests.blood`, 6/6 |
| unit | Rust bridge protocol tests | PASS | `cargo test`, 3/3 |
| bridge | file + injected-live smoke | PASS | `scripts/bridge_smoke.py` with committed CC0 Opus fixture |
| bridge | stress malformed/silence/cancel/repeat | PASS | `scripts/bridge_stress.py`, 11/11 including pause/resume and virtual capture checks |
| file | Russian WAV transcription | PASS | GUI and CLI transcribed diagnostic WAV earlier; committed fixture is Opus |
| file | Opus-in-Ogg decode | PASS | ffmpeg fallback; benchmark rows transcribe instead of decoder error |
| file | varied rate/channels | PASS synthetic | 44.1 kHz stereo corpus rows decode/transcribe |
| file | unknown extension rejection | PASS | stress explicit `.bin` rejection |
| file | invalid/corrupt/truncated decode | PASS | stress garbage/truncated WAV errors clearly |
| file | cancellation | PASS | stress cancellation passes; GUI cancel on 30 min Opus job reaches terminal `Cancelled` state |
| file | multi-file queue | PARTIAL | sequential semicolon-separated queue implemented in Blood UI; not click-tested |
| file | retry invalid files | PARTIAL | manual retry by correcting path and clicking Transcribe again; no per-item retry state yet |
| file | drag/drop | BLOCKED | official Blood UI v0.0.26 has no implemented drop API found; no substitute used |
| file | file picker | BLOCKED | official Blood UI v0.0.26 has no cross-platform picker API found; native path field used |
| export | TXT/SRT/VTT/JSON schema | PASS | CLI JSON verified; exporters unit-tested; UI TXT button clicked and edited TXT content verified on disk |
| export | no unexpected overwrite | PARTIAL | UI unique suffix; CLI requires `--overwrite`; automated overwrite matrix pending |
| live | injected fixture start/stop/final flush | PASS | smoke; clearly labelled `simulated_input:true` |
| live | real microphone capture | BLOCKED | no microphone available in this VM |
| live | permissions/denial | BLOCKED | requires real OS microphone hardware/permission state |
| live | device list/select | PARTIAL | Devices click opened native select and showed `(default)` in VM; real microphone still unavailable |
| live | hot-unplug | BLOCKED | requires hardware |
| live | bounded queue/backpressure | PARTIAL | bounded `sync_channel(64)` plus overflow event implemented; no forced overload capture test yet |
| live | pause/resume | PASS (injected), hardware-untested | injected pause drop validated: recognized/input ratio 0.595; paused audio intentionally discarded |
| UI | native Blood rendered window | PASS | real Linux window screenshot, no HTML/Electron substitute |
| UI | black/white themes | PASS | real native screenshots committed for empty/completed states in both themes |
| UI | timestamps in transcript | PASS | commit lines prefixed with `[hh:mm:ss.mmm]`; visible in committed screenshots |
| UI | keyboard shortcuts and search | PARTIAL | Ctrl+Enter/Ctrl+T/Ctrl+X compile; pointer click matrix covered file/live/theme/cancel/export; search typed manually and counted matches |
| UI | editable/selectable transcript | PARTIAL | genuine official single-line TextField manually edited in Linux UI; full multiline editor remains blocked by Blood editor ownership API |
| UI | clipboard copy paragraph/all | PASS manual Linux | official Runner host clipboard write pasted into external Chrome address bar; paragraph selection logic unit-tested |
| privacy | local-only history opt-in/delete | PASS manual Linux | opt-in saved mode-0600 JSON; delete removed history directory |
| privacy | silence hallucination | PASS fixture | 3 s digital silence produced zero words in stress test |
| privacy | white-noise hallucination | PASS fixture | 3 s white noise produced zero words in stress test |
| security | model checksum validation | PASS | valid load + corrupt hash rejection in stress |
| security | no shell injection | PASS/PARTIAL | decode paths passed as argv without shell; static review, no fuzz corpus yet |
| reliability | memory growth 30–60min | PASS stress | two sequential ~30 min Opus files in one bridge: end RSS 83,848 KiB, peak 99,480 KiB, no runaway growth |
| benchmark | 500–1000+ synthetic rows | PASS | 900-row generated corpus; 720-row dev split measured |
| benchmark | fixed held-out split | PASS | 180 rows measured once after iteration decisions; artifacts committed |
| benchmark | natural FLEURS validation full en/ru/uk split | PASS | 1075/1075 rows valid, CC-BY-SA-4.0 local cache, artifacts committed; Common Voice still TODO |
| platform | Linux x86_64 | PASS/PARTIAL | development VM only |
| platform | macOS arm64 | TODO | not claimed |
| platform | Windows x86_64 | TODO | not claimed |

## Final pre-push verification

Final Linux x86_64 run before the benchmark/bugfix commit:

- `blood check`: pass.
- `blood lint`: pass with zero findings after grouping CLI batch parameters into `BatchRequest`.
- `blood test transcript_tests.blood`: 6/6 pass, including transcript export/monotonicity, bridge JSON decoding, hotword parsing, semicolon queue parsing, and copy-paragraph selection.
- `blood build`: pass.
- `cargo fmt --check`: pass for bridge-owned sources.
- `cargo test` / release build: 3/3 pass / pass.
- `scripts/bridge_smoke.py`: pass; fixture file RTF 12.55x, injected live EOF finished, `simulated_input: true`.
- `scripts/bridge_stress.py`: 11/11 pass, including explicitly non-microphone virtual `alsa:null` cpal backpressure/stop/silence plus injected pause/resume (recognized audio 2.360s vs furthest injected input 4.053s, ratio 0.582).
- Settings persistence: manually clicked the real Linux UI theme toggle; `~/.config/tiny/settings.txt` was created mode 0600 with only `dark/lang/mode` (later versions also persist the `history` opt-in boolean), and a restart restored the white theme. Transcript/path/hotwords are not persisted in settings.
- Multi-file invalid-item queue: manually queued `/definitely/missing.wav` before the valid Nokia fixture in the real Linux UI; the missing item produced a visible error and the queue still advanced to the valid file, whose transcript completed. No overwrite or stall occurred.
- Local history: manually enabled the real Linux UI switch, transcribed the Nokia fixture, verified `history/transcript-1.json` mode 0600 with schema-versioned word JSON, then clicked Delete history and verified the directory was removed. Settings contain only the boolean opt-in, not transcript text.
- Clipboard/edit: manually transcribed the Nokia fixture in the real Linux UI, edited the genuine single-line transcript field, clicked Copy all, pasted the edited ASCII text into the external Chrome address bar, clicked TXT, and verified the unique exported file contained exactly the edited text. Cyrillic input automation itself was unreliable in the VNC typing layer, so Unicode editing was not separately automation-proven; the field already contained and displayed Cyrillic transcript text.
