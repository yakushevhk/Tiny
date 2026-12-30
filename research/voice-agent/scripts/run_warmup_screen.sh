#!/usr/bin/env bash
# Screening Pareto sweep for adaptive fast-cadence warmup. Full n>=100 confirmation is
# still required before adopting a different default.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
OUT="${OUT:-/tmp/tiny-warmup-screen}"
MANIFEST="${MANIFEST:-/tmp/tiny-chunk-sweep/manifest-screening.jsonl}"
if [ ! -f "$MANIFEST" ]; then MANIFEST=/tmp/tiny-voice-latency110-trimmed-manifest.jsonl; fi
mkdir -p "$OUT"
for WARMUP in 200 400 800; do
  if [ "$WARMUP" = 800 ] && [ -f /tmp/tiny-chunk-sweep/chunk100/summary.json ]; then
    echo "warmup 800ms reusing exact chunk100 screening run"
    rm -rf "$OUT/warmup800"; cp -a /tmp/tiny-chunk-sweep/chunk100 "$OUT/warmup800"
    [ ! -f /tmp/tiny-chunk-sweep/chunk100-resources.json ] || cp /tmp/tiny-chunk-sweep/chunk100-resources.json "$OUT/warmup800-resources.json"
    continue
  fi
  echo "warmup ${WARMUP}ms"
  python3 research/voice-agent/scripts/run_live_benchmark_monitored.py \
    "$MANIFEST" --bridge bridge/target/release/tiny-bridge \
    --out "$OUT/warmup$WARMUP" --resources "$OUT/warmup$WARMUP-resources.json" \
    --rows-per-lang "${ROWS:-20}" \
    --redecode-onset-ms 80 --redecode-refresh-ms 80 \
    --redecode-backoff-ms 640 --redecode-warmup-ms "$WARMUP" \
    --final-beam 3 \
    >"$OUT/warmup$WARMUP.log" 2>&1
done
python3 - "$OUT" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1]); rows=[]
for w in [200,400,800]:
 s=json.load(open(out/f'warmup{w}/summary.json'))['overall']
 rows.append({'warmup_ms':w,'wer':s['wer'],'ttfp_onset_p50':s['ttfp_onset_p50'],'ttfp_onset_p95':s['ttfp_onset_p95'],'ttfsw_onset_p50':s['ttfsw_onset_p50'],'ttfsw_onset_p95':s['ttfsw_onset_p95'],'ttfa_p50':s['ttfa_p50'],'ttfa_p95':s['ttfa_p95'],'partials_mean':s['partials_mean'],'overflow_rows':s['overflow_rows']})
res={'note':'screening adaptive warmup sweep; not adoption evidence until paired full n>=100 confirmation','rows':rows}
(out/'warmup-screen-summary.json').write_text(json.dumps(res,indent=2)+'\n')
print(json.dumps(res,indent=2))
PY
