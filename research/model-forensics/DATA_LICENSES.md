# Model-forensics data and artifact licenses

Audit-only notes; not legal advice.

- TinyASR runtime model/card/training example source: Apache-2.0 as published in `TelegramMessenger/TinyASR` model card/repository materials. Runtime artifacts are downloaded externally and are not vendored into this git repository.
- Silero VAD: upstream Silero VAD is MIT; the exact ONNX bytes used here are redistributed through the TinyASR model repository. SHA256 is recorded in `inventory/artifact-manifest.json`.
- Google FLEURS validation benchmark rows: CC-BY-SA-4.0. Audio is not vendored. Measurement rows contain reference text needed for reproducibility; attribution and license are recorded in `scripts/download_fleurs.py` and `benchmark/results/DATA_LICENSES.md`.
- Synthetic Tiny benchmark scripts: fictional text generated for Tiny testing. Audio is synthesized locally and not vendored.
- Piper Dmitri voice: MIT according to `rhasspy/piper-voices` repository metadata; upstream voice-data provenance is not further specified in the pinned metadata. Exact local voice/config SHA256 values are in the committed corpus provenance JSON.
- Vosk small Russian reference model `vosk-model-small-ru-0.22`: Apache-2.0 according to the upstream Vosk model table. The model zip is not vendored; zip SHA256 `961d5ff98a17f4aa6de69864d0aa71fa5bac682301d2b5d17a3f24c5c99a46d4` is recorded in `results/vosk-tempo-summary.json`.
- No private speech, real personal voice samples, protected music, proprietary audio, secrets, or credentials are included in the forensic artifacts.

Important labeling rule: synthetic quiet rows are gain-reduced ordinary speech, not human whisper. Fast/slow rows are digital tempo perturbations, not natural fast/slow human speech.
