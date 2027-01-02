#!/bin/sh
# Reproduce the opt-in dictionary file benchmark. Requires generated local synthetic
# corpora at the paths recorded in the manifests; no network or private audio is used.
set -eu
EDGE_MANIFEST=${1:-research/runtime-opt/data/edge-corpus-manifest.jsonl}
DEV_MANIFEST=${2:-research/runtime-opt/data/dictionary-eval-dev-manifest.jsonl}
OUT=${3:-research/runtime-opt/results}
HOTWORDS='Ася Морозова,Nokia,WiFi,FIC West,Amber Vale,ticket,deploy,код подтверждения,confirmation code,код підтвердження'
VAD_ON=0.08
VAD_OFF=0.04
# Dev rows are the fixed 216-row edge-dev selection plus two robustness non-speech controls.
python3 scripts/benchmark_file.py "$DEV_MANIFEST" --split all --out "$OUT/dict-dev-off" --vad-on "$VAD_ON" --vad-off "$VAD_OFF"
python3 scripts/benchmark_file.py "$DEV_MANIFEST" --split all --out "$OUT/dict-dev-on" --vad-on "$VAD_ON" --vad-off "$VAD_OFF" --hotwords "$HOTWORDS" --context-score 3.0
python3 research/runtime-opt/scripts/evaluate_dictionary.py "$OUT/dict-dev-off/results.jsonl" "$OUT/dict-dev-on/results.jsonl" --targets "$HOTWORDS" > "$OUT/dictionary-dev-paired.json"
# Final heldout rows are the untouched edge heldout split. They contain no non-speech
# control rows; negative-control evidence is therefore reported from the dev control rows.
python3 scripts/benchmark_file.py "$EDGE_MANIFEST" --split heldout --out "$OUT/dict-heldout-off" --vad-on "$VAD_ON" --vad-off "$VAD_OFF"
python3 scripts/benchmark_file.py "$EDGE_MANIFEST" --split heldout --out "$OUT/dict-heldout-on" --vad-on "$VAD_ON" --vad-off "$VAD_OFF" --hotwords "$HOTWORDS" --context-score 3.0
python3 research/runtime-opt/scripts/evaluate_dictionary.py "$OUT/dict-heldout-off/results.jsonl" "$OUT/dict-heldout-on/results.jsonl" --targets "$HOTWORDS" > "$OUT/dictionary-heldout-paired.json"
