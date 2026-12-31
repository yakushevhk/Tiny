# TinyASR Rules/Blood R&D prototype (isolated)

Isolated symbolic-recognition research, not part of the production Tiny neural application and not open-vocabulary ASR. Full evidence, negative results and reproduction commands: `WEIGHTS_TO_RULES.md`.

Current state:

- pure Blood CLI/runtime: WAV/PCM16 16 kHz mono, explicit FFT/mel/cepstrum frontend, finite-lexicon DTW, VAD, incremental 10/20/40 ms streaming, genuine `stream-stdin` PCM input, partial/stable/final/unknown events;
- no runtime ML/LLM/ONNX/Python/Rust ASR/network/teacher/model-file dependency or hidden neural fallback;
- current frozen artifact `artifacts/rules-msw-distinct50-train80-segmental-context-hybrid.json`: 50 exact-speaker isolated Russian words, causal speech templates, teacher-guided composite templates, 171 teacher-aligned tri-context phone units, explicit duration/context/rejection rules;
- instrumented TinyASR is used offline only for forced TDT alignment/activation supervision; it is never needed by the runtime;
- untouched speaker-disjoint heldout streaming result: 80.5% stable correct/all, 96.7% first-stable accuracy, 205 ms energy-boundary stable p95, 85.5% final correct/all, 3.25% wrong/all;
- continuous Russian OOV remains the blocking safety problem: 5.8% heldout rows still have an accepted final event and 8.7% an accepted stable event, so do not scale or treat this as continuous-speech ASR;
- pinned Metal-reference audit: `METAL_REFERENCE.md`; it is an offline neural-inference oracle reference only, not a runtime shortcut.

Build/test:

```sh
cd research/rules-blood
blood check .
blood test .
blood build . -o /tmp/tiny-rules
/tmp/tiny-rules deps
/tmp/tiny-rules recognize artifacts/rules-msw-distinct50-train80-segmental-context-hybrid.json input.wav
/tmp/tiny-rules stream artifacts/rules-msw-distinct50-train80-segmental-context-hybrid.json input.wav 20 100
cat input.pcm | /tmp/tiny-rules stream-stdin artifacts/rules-msw-distinct50-train80-segmental-context-hybrid.json 20 100
```

Exact artifact/binary hashes, paired teacher CPU evidence, raw JSONL outputs, and wall-clock paced stdin soak evidence are recorded in `WEIGHTS_TO_RULES.md` and `results/`; do not trust older numbers for newer artifacts.
