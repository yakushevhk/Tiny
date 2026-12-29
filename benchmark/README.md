# Benchmark data policy

Generated audio and TTS voice models are not committed. The committed `benchmark/results/*.jsonl` files contain transcripts/metrics only, not speech recordings.

## Synthetic corpus generation

```bash
python3 -m pip install --user piper-tts
python3 scripts/download_tts_voices.py --out benchmark/tts-voices
PATH="$HOME/.local/bin:$PATH" python3 scripts/generate_synth_corpus.py \
  --out /tmp/tiny-corpus-900 --voice-dir benchmark/tts-voices --workers 8
```

Default output: 900 rows = 75 base utterances per language × 3 languages × 4 variants (`clean16k`, `opus32k`, deterministic white noise, 44.1 kHz stereo). Every fifth base utterance is fixed held-out; the rest is dev. Tuning is allowed only on dev. The held-out split must not be used for iterative tuning.

The source utterances are programmatic fictional scripts: numbers, money, dates, names, brands/acronyms, code-switch, fillers, pauses, short and long sentences. Phone-like or personal-looking identifiers must remain fictional; no private recordings or real personal data are used.

## TTS voice licenses and attribution

- `ru_RU-dmitri-medium`: dataset license CC0 (Piper model card).
- `en_US-libritts_r-medium`: dataset license CC BY 4.0; attribution: LibriTTS-R / Piper `libritts_r` voice, see rhasspy/piper-voices model card.
- `uk_UA-lada-medium`: dataset license Apache 2.0 (OpenTTS Lada), see rhasspy/piper-voices model card.
- `fixtures/piper-ru-digits.opus` is generated locally from the CC0 Russian Dmitri Piper voice. It is a tiny test fixture, not a corpus asset.

The generator also has an `--engine espeak` fallback. eSpeak-ng is GPLv3 as a tool; its Ukrainian fallback uses a Russian voice proxy and is therefore only a stress fixture, not representative Ukrainian speech. Piper is the default and preferred engine.

## Natural FLEURS validation cache

`scripts/download_fleurs.py` downloads the complete public `google/fleurs` validation split for `en_us`, `ru_ru`, and `uk_ua` into an external local cache (default `/tmp/tiny-fleurs-validation`) and writes a compatible manifest. FLEURS is CC-BY-SA-4.0; attribution and dataset metadata are written to `DATASET.json`. The audio is not vendored into this repository. These rows are marked `heldout` so they are not used for iterative tuning.

Common Voice full splits are still not integrated. Do not commit restricted datasets, copyrighted music, protected recordings, confidential audio, or real personal data.
