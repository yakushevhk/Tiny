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

- `ru_RU-dmitri-medium`: rhasspy/piper-voices Hugging Face repository metadata license MIT; upstream voice-data provenance is not further specified there.
- `en_US-libritts_r-medium`: rhasspy/piper-voices repository metadata license MIT; source dataset LibriTTS-R is CC BY 4.0, attribution: LibriTTS-R / Piper `libritts_r` voice.
- `uk_UA-lada-medium`: rhasspy/piper-voices Hugging Face repository metadata license MIT; upstream voice-data provenance is not further specified there.
- `fixtures/piper-ru-digits.opus` is generated locally from the Russian Dmitri Piper voice. It is a tiny synthetic test fixture, not a corpus asset.

The generator also has an `--engine espeak` fallback. eSpeak-ng is GPLv3 as a tool; its Ukrainian fallback uses a Russian voice proxy and is therefore only a stress fixture, not representative Ukrainian speech. Piper is the default and preferred engine.

## Independent edge-quality corpus generation

```bash
PATH="$HOME/.local/bin:$PATH" python3 scripts/generate_edge_corpus.py   --out /tmp/tiny-edge-corpus2 --voice-dir benchmark/tts-voices --workers 8
```

Output used for the final measurements: 576 rows = 72 base scripts/language-variant combinations expanded across conditions, split into 432 dev rows and 144 independent heldout rows. Conditions include clean, synthetic white noise, fast `atempo=1.35`, and gain-reduced `-24/-36/-48 dB` variants. Gain-reduced ordinary synthetic speech is deliberately labelled `quiet`, not whisper; no native whisper corpus was available or claimed. Scripts cover quiet onset, connected speech, tongue twisters, pauses/breaths, code-switch, digits/money, and hotword entities. Rows were generated once and then stratified deterministically; only dev rows guided selection.

Score hotword runs with:

```bash
python3 scripts/score_hotword_benchmark.py RESULTS/results.jsonl
```

## Controlled degradation corpus

```bash
python3 scripts/generate_degradation_corpus.py \
  --out /tmp/tiny-degradation-corpus --voice-dir benchmark/tts-voices --workers 8
for v in clean clip echo opus16k; do
  python3 scripts/benchmark_file.py /tmp/tiny-degradation-corpus/manifest.jsonl \
    --out /tmp/tiny-deg-$v --split all --variant $v --beam 4 --vad-on 0.08 --vad-off 0.04
done
```

This creates 36 deterministic base scripts x clean/clipping/echo/Opus-16k variants (144 rows). It is a controlled degradation corpus, not natural accented speech and not a tuning set.

## Natural FLEURS validation cache


`scripts/download_fleurs.py` downloads the complete public `google/fleurs` validation split for `en_us`, `ru_ru`, and `uk_ua` into an external local cache (default `/tmp/tiny-fleurs-validation`) and writes a compatible manifest. FLEURS is CC-BY-SA-4.0; attribution and dataset metadata are written to `DATASET.json`. The audio is not vendored into this repository. These rows are marked `heldout` so they are not used for iterative tuning.

Common Voice 17 is not integrated: it is no longer directly available from the former Hugging Face repository and requires separate Mozilla Data Collective access credentials/terms. Do not commit restricted datasets, copyrighted music, protected recordings, confidential audio, or real personal data.
