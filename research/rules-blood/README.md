# TinyASR Rules/Blood R&D prototype (isolated)

This is an isolated symbolic-recognition research prototype, not part of the production Tiny application and not a neural-runtime replacement. The current state is a real limited-vocabulary Russian proof-of-concept in pure Blood, but it is **not** open-vocabulary ASR and not exact TinyASR equivalence.

See `WEIGHTS_TO_RULES.md` for the full evidence report. In short:

- pure Blood CLI/library: WAV/PCM16 16 kHz, VAD, batch recognition, injected streaming chunks 10/20/40 ms, partial/stable/final/unknown;
- runtime has no ML/LLM/ONNX/Rust/Python ASR, network, teacher call, hidden dense neural layers, or implicit fallback;
- 35-command licensed CC-BY-4.0 Russian MSC corpus, 1,625 files, checksummed manifest;
- main artifact: explicit MFCC+delta/DTW barycenter rules, 70 templates, finite lexicon;
- measured heldout raw top-1 accuracy 90.625%, accepted coverage 78.906%, accepted accuracy 95.545%, false accept among accepted 4.455%;
- 100 silence/noise/tone/OOV continuous-Russian controls: zero false accepts;
- word-end to correct stable p95 138 ms for emitted correct stable events, with correct-stable coverage 44.9% and first-stable wrong rate 0.39%;
- streaming simulation CPU ~0.0266 CPU-seconds per audio second vs ~0.107 for the teacher file-mode process on identical clips; narrow-domain comparison only.

Important boundaries: recording-session proxy split is not verified speaker-disjoint; digital quiet/tempo tests are not whisper/natural fast human speech; all measurements are injected files, not microphone capture; hypothesis A exact joiner inequalities are real but 0/5000 sampled Cyrillic pairs are universally decisive, so they are not standalone non-neural ASR rules.

Build/test:

```sh
cd research/rules-blood
blood check .
blood test .
blood build . -o /tmp/tiny-rules
/tmp/tiny-rules deps
/tmp/tiny-rules recognize artifacts/rules-c-dtw.json input.wav
/tmp/tiny-rules stream artifacts/rules-c-dtw.json input.wav 20 100
```

The earlier infrastructure-only scaffold is preserved as non-compiled text copies under `legacy/` (and in git history at `9566acd493753692fe70c6d21a859dc5cde16934`). The current compiled recognition path is `math16.blood`, `frontend16.blood`, `rules_runtime.blood`, `rules_stream.blood`, and `main.blood`.
