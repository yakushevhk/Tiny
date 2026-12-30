#!/usr/bin/env bash
# Screening comparison for stable-prefix/hidden-tail transient presentation. This is
# a display-policy experiment, not an accuracy improvement claim.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
OUT="${OUT:-/tmp/tiny-stable-display-screen}"
MANIFEST="${MANIFEST:-/tmp/tiny-chunk-sweep/manifest-screening.jsonl}"
if [ ! -f "$MANIFEST" ]; then MANIFEST=/tmp/tiny-voice-latency110-trimmed-manifest.jsonl; fi
mkdir -p "$OUT"
for MODE in open stable hidetail; do
  if [ "$MODE" = open ] && [ -f /tmp/tiny-chunk-sweep/chunk100/summary.json ]; then
    echo "stable display open reusing exact chunk100 screening run"
    rm -rf "$OUT/open"; cp -a /tmp/tiny-chunk-sweep/chunk100 "$OUT/open"
    [ ! -f /tmp/tiny-chunk-sweep/chunk100-resources.json ] || cp /tmp/tiny-chunk-sweep/chunk100-resources.json "$OUT/open-resources.json"
    continue
  fi
  EXTRA=()
  case "$MODE" in
    stable) EXTRA=(--stable-partials) ;;
    hidetail) EXTRA=(--stable-partials --hide-stream-tail) ;;
  esac
  echo "stable display ${MODE}"
  python3 research/voice-agent/scripts/run_live_benchmark_monitored.py \
    "$MANIFEST" --bridge bridge/target/release/tiny-bridge \
    --out "$OUT/$MODE" --resources "$OUT/$MODE-resources.json" \
    --rows-per-lang "${ROWS:-20}" \
    --redecode-onset-ms 80 --redecode-refresh-ms 80 \
    --redecode-backoff-ms 640 --redecode-warmup-ms 800 \
    --final-beam 3 "${EXTRA[@]}" \
    >"$OUT/$MODE.log" 2>&1
done
python3 - "$OUT" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1]); rows=[]
for mode in ['open','stable','hidetail']:
 s=json.load(open(out/mode/'summary.json'))['overall']
 rows.append({'mode':mode,'wer':s['wer'],'ttfp_onset_p50':s['ttfp_onset_p50'],'ttfp_onset_p95':s['ttfp_onset_p95'],'ttfsw_onset_p50':s['ttfsw_onset_p50'],'ttfsw_onset_p95':s['ttfsw_onset_p95'],'ttfa_p50':s['ttfa_p50'],'ttfa_p95':s['ttfa_p95'],'partials_mean':s['partials_mean'],'partial_edit_mean':s['partial_edit_mean'],'revision_per_audio_minute_mean':s.get('partial_revision_per_audio_minute_mean',0),'overflow_rows':s['overflow_rows']})
res={'note':'screening transient display policy; stable means only presentation is filtered, not recognition certainty','rows':rows}
(out/'stable-display-summary.json').write_text(json.dumps(res,indent=2)+'\n')
print(json.dumps(res,indent=2))
PY
