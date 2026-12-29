#!/usr/bin/env bash
# Fine-tune a matching Zapformer c6 checkpoint using the custom Icefall recipe.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
TRAINING_ROOT=${TRAINING_ROOT:-$HERE/support}
: "${EXP_DIR:?Set EXP_DIR to a new experiment directory}"
: "${INIT_CKPT:?Set INIT_CKPT to the matching float32 .pt or .safetensors}"
: "${TOK_DIR:?Set TOK_DIR}"
: "${MIX_JSON:?Set MIX_JSON}"
: "${DEV_CUTS:?Set DEV_CUTS}"
: "${MODEL_LANGS:?Comma-separated tokenizer language codes, in training order}"
PYTHON=${PYTHON:-python3}
GPUS=${GPUS:-0}
START_STEP=${START_STEP:-1000}
END_STEP=${END_STEP:-6000}
COOLDOWN_STEPS=${COOLDOWN_STEPS:-1500}
CONFIG=${CONFIG:-$HERE/recipes/zapformer_c6.json}
EXTRA_ARGS=()
if [[ -n "${ICEFALL_ROOT:-}" ]]; then
  EXTRA_ARGS+=(--icefall-root "$ICEFALL_ROOT")
fi
exec "$PYTHON" "$HERE/run.py" "${EXTRA_ARGS[@]}" --training-root "$TRAINING_ROOT" \
  --config "$CONFIG" --exp-dir "$EXP_DIR" --init "$INIT_CKPT" --tok-dir "$TOK_DIR" \
  --mix "$MIX_JSON" --dev "$DEV_CUTS" --langs "$MODEL_LANGS" --gpus "$GPUS" \
  --start-step "$START_STEP" --end-step "$END_STEP" --cooldown "$COOLDOWN_STEPS" "$@"
