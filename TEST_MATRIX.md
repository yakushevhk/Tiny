# Test matrix

Legend: PASS = verified in this VM, PARTIAL = implemented but not sufficiently validated, BLOCKED = environment/upstream limitation, TODO = not implemented yet.

| area | case | status | evidence / blocker |
|---|---|---|---|
| build | Blood `check` | PASS | `blood check` rc=0 on Linux x86_64 |
| build | Blood `lint` | PASS | rc=0; one advisory for CLI argument grouping remains |
| unit | transcript/export/protocol tests | PASS | `blood test transcript_tests.blood`, 4/4 |
| unit | Rust bridge tests | PARTIAL | `cargo test` runs but currently has no bridge-specific unit tests; smoke covers integration |
| file | Russian WAV transcription | PASS | GUI and CLI transcribed diagnostic `fleurs-1609.wav` |
| file | export TXT/SRT/VTT/JSON | PASS CLI/PARTIAL UI | CLI verified TXT/SRT; exporters unit-tested; UI export path not click-tested yet |
| file | unknown extension rejection | TODO | bridge implements explicit rejection; automated fixture missing |
| file | invalid/corrupt decode | TODO | bridge errors exist; automated fixture missing |
| file | cancellation | TODO | protocol support exists; no deterministic long-file cancellation test yet |
| file | drag/drop | BLOCKED | official Blood UI v0.0.26 has no implemented drop API found; no substitute used |
| file | file picker | BLOCKED | official Blood UI v0.0.26 has no cross-platform picker API found; native path field used |
| live | injected fixture start/stop/final flush | PASS | `scripts/bridge_smoke.py`; clearly labelled `simulated_input:true` |
| live | real microphone capture | BLOCKED | no microphone available in this VM |
| live | permissions/denial | BLOCKED | requires real OS microphone hardware/permission state |
| live | no devices | TODO | cpal error path exists; no controlled fixture yet |
| live | hot-unplug | BLOCKED | requires hardware |
| live | bounded queue/backpressure | PARTIAL | bounded `sync_channel(64)` plus `overflow` event implemented; stress test pending |
| live | pause/resume | PARTIAL | controls exist; protocol test pending; paused audio is dropped by design |
| UI | native Blood rendered window | PASS | real Linux window screenshot, no HTML/Electron substitute |
| UI | black/white themes | PARTIAL | toggle implemented; screenshot matrix pending |
| UI | editable/selectable transcript | PARTIAL/BLOCKED | raw text visible/searchable; full editor integration limited by public SharedDocument streaming API |
| security | model checksum validation | PASS | script + bridge verification; mismatch negative test pending |
| security | no unexpected overwrite | PARTIAL | UI unique suffix; CLI requires `--overwrite`; tests pending |
| reliability | corrupt model | TODO | hash path expected to reject before load; automated negative test pending |
| reliability | memory growth 30–60min | TODO | stress harness not yet written |
| platform | Linux x86_64 | PASS/PARTIAL | development VM only |
| platform | macOS arm64 | TODO | not claimed |
| platform | Windows x86_64 | TODO | not claimed |
