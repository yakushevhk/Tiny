# TinyASR Rules/Blood R&D prototype (isolated)

Isolated symbolic-recognition research, not part of the production Tiny neural application and not open-vocabulary ASR. Full evidence, negative results and reproduction commands: `WEIGHTS_TO_RULES.md`.

Current state:

- pure Blood CLI/runtime: WAV/PCM16 16 kHz mono, explicit FFT/mel/cepstrum frontend, finite-lexicon DTW, VAD, incremental 10/20/40 ms streaming, genuine `stream-stdin` PCM input, partial/stable/final/unknown events;
- no runtime ML/LLM/ONNX/Python/Rust ASR/network/teacher/model-file dependency or hidden neural fallback;
- final validated artifact `artifacts/rules-union-validated.json`: 35 commands, 340 explicit templates from a union of speech-only whole-word DTW and teacher-guided context-dependent phone-composite rules;
- instrumented TinyASR is used offline only for forced TDT alignment/activation supervision; it is never needed by the runtime;
- current MSC heldout (not exact-speaker clean; methodologically contaminated by earlier exploratory inspection): raw top1 93.75%, accepted coverage 96.88%, accepted-correct/all 92.19%, false accepts among accepted 4.84%;
- deterministic digital tempo cascade improves digital fast speech: raw 80.47→90.62% at 1.2x and 52.34→88.67% at 1.4x; this is not natural fast human speech evidence;
- batch negative controls: 100/100 silence/white-noise/tone/continuous-Russian-OOV whole-file inputs produce zero accepted insertions;
- critical limitation: streaming segmentation of continuous Russian OOV produces many false command fragments; do not use this as continuous-speech rejection evidence;
- provisional-endpoint stable emission now reaches 89.06% first-stable correct coverage at 92.68% first-stable accuracy and word-end→stable p95 245 ms on the contaminated/session-proxy MSC heldout; exact-speaker-clean evidence remains missing.

Build/test:

```sh
cd research/rules-blood
blood check .
blood test .
blood build . -o /tmp/tiny-rules
/tmp/tiny-rules deps
/tmp/tiny-rules recognize artifacts/rules-union-validated.json input.wav
/tmp/tiny-rules stream artifacts/rules-union-validated.json input.wav 20 100
cat input.pcm | /tmp/tiny-rules stream-stdin artifacts/rules-union-validated.json 20 100
```

Exact artifact/binary hashes and the 30-minute wall-clock paced stdin soak are recorded in `WEIGHTS_TO_RULES.md` only after regeneration; do not trust older numbers for newer artifacts.
