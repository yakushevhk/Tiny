# Benchmarks

Status: initial bridge-level baseline only. These are not app-release quality claims and not a comparison against other ASR systems.

## Fixed baseline

- TinyASR upstream commit: `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`
- Runtime model: `en-ru-uk.tzf`, SHA256 `78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69`
- VAD: `silero_vad.onnx`, SHA256 `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31`
- tinypar: `tinypar.tpar`, SHA256 `0a1d94dd4580a67ba3a38946ff66681e2640bf02e411604410a12b6103896ac9`
- Host: Linux x86_64 development VM, exact CPU not yet captured in this table
- Bridge: 4 inference threads, pristine upstream model/pipeline, no weight modification

## Smoke measurement

Command:

```bash
python3 scripts/bridge_smoke.py --audio /tmp/tinyasr-russian-reverse/data/examples/fleurs-1609.wav
```

Observed on 2026-12-29 in this VM:

| mode | audio seconds | elapsed seconds | realtime factor | notes |
|---|---:|---:|---:|---|
| file | 12.06 | 0.201 | 60.04x | one Russian FLEURS-derived local diagnostic WAV |
| live injected | 8.384 | 3.229 | n/a | injected-file fixture after 3 s manual stop; **not a microphone test** |

The file result is a single short sample and must not be generalized. Earlier reverse-engineering EOU patch measurements (`synthetic WER 6.73→5.80`, `FLEURS100 5.33→5.11`) were preliminary, used a patched pipeline, and are not claims about this pristine baseline.

## Planned fixed corpus

Target held-out corpus requirements are tracked in `TEST_MATRIX.md`: 500–1000+ legal varied RU/EN/UK samples, licensed FLEURS/Common Voice splits where available, synthetic spoken scripts for digits/money/dates/acronyms/names/code-switch/pauses/noise/reencoding/sample-rate/channel variation, and 30–60 minute stress sessions. Evaluation examples must never be used for training; no training is in scope at all.

## Iteration protocol

1. Measure pristine baseline on fixed dev split.
2. Change exactly one pipeline behavior.
3. Measure same audio with same normalization.
4. Compare paired bootstrap confidence intervals and bucket regressions.
5. Roll back regressions; document unresolved limitations.

No metric may be reported without exact host, command, model hash, corpus hash/manifest, and raw JSON output.
