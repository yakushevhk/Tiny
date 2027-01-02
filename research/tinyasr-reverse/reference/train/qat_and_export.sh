#!/usr/bin/env bash
# Average float checkpoints, run QAT, export with the model-specific Zapformer exporter.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${EXP_DIR:?Float experiment directory}"
: "${QAT_DIR:?New QAT experiment directory}"
: "${SOUP_CKPTS:?Comma-separated float checkpoint steps}"
EXPORT_SCRIPT=${EXPORT_SCRIPT:-$HERE/export_tzf_zapformer.py}
: "${OUT_TZF:?Output path ending in .tzf.gz}"
: "${TOK_DIR:?Set TOK_DIR}"
PYTHON=${PYTHON:-python3}
[[ "$OUT_TZF" == *.tzf.gz ]] || { echo 'OUT_TZF must end in .tzf.gz' >&2; exit 1; }
[[ ! -e "$OUT_TZF" && ! -e "${OUT_TZF%.gz}" ]] || { echo 'Output already exists' >&2; exit 1; }
IFS=',' read -r -a steps <<< "$SOUP_CKPTS"
inputs=(); start=0
for step in "${steps[@]}"; do
  [[ "$step" =~ ^[0-9]+$ ]] || { echo "Invalid step: $step" >&2; exit 1; }
  inputs+=("$EXP_DIR/checkpoint-$step.pt")
  if ((step > start)); then start=$step; fi
done
soup="$EXP_DIR/avg_float_soup.pt"
"$PYTHON" "$HERE/checkpoint.py" "${inputs[@]}" --output "$soup" --step "$start"
qat_steps=${QAT_STEPS:-1500}
INIT_CKPT="$soup" EXP_DIR="$QAT_DIR" START_STEP="$start" END_STEP=$((start + qat_steps)) \
  COOLDOWN_STEPS="$qat_steps" V5_FREEZE_DEC_JOIN=1 \
  bash "$HERE/finetune.sh" --qat --lr-scale 0.105 --save-every "${SAVE_EVERY:-300}"
final="$QAT_DIR/checkpoint-$((start + qat_steps)).pt"
[[ -f "$final" ]] || { echo "Expected checkpoint is missing: $final" >&2; exit 1; }
mkdir -p -- "$(dirname -- "$OUT_TZF")"
V5_LANGS="${V5_LANGS:-${MODEL_LANGS:-}}" "$PYTHON" "$EXPORT_SCRIPT" "$final" "$TOK_DIR" "${OUT_TZF%.gz}" --int4 1 --int8 0
gzip -9 -n "${OUT_TZF%.gz}"
gzip -t "$OUT_TZF"
