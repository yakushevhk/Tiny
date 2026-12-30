#!/usr/bin/env bash
# Realtime-injected input-chunk sweep for the selected adaptive live configuration.
# This changes only test-harness audio delivery chunking, not model weights or encoder chunks.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
OUT="${OUT:-/tmp/tiny-chunk-sweep}"
MANIFEST="${MANIFEST:-/tmp/tiny-voice-latency110-trimmed-manifest.jsonl}"
ROWS="${ROWS:-20}"
mkdir -p "$OUT"
python3 - "$MANIFEST" "$OUT/manifest-screening.jsonl" "$ROWS" <<'PY'
import json,random,sys
src,out,n=sys.argv[1],sys.argv[2],int(sys.argv[3])
rows=[json.loads(x) for x in open(src) if x.strip()]
by={}
for r in rows:
 if r.get('split')=='dev': by.setdefault(r.get('variant',''),[]).append(r)
rnd=random.Random(17)
sel=[]
# Round-robin variants so the screening set covers clean/fast/quiet/noise/rate rows.
while len(sel)<n and by:
 for k in sorted(list(by)):
  if not by[k]: del by[k]; continue
  sel.append(by[k].pop(0))
  if len(sel)>=n: break
open(out,'w').write(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in sel))
PY
for CHUNK in 40 80 100 160 320; do
  echo "chunk ${CHUNK}ms"
  python3 research/voice-agent/scripts/run_live_benchmark_monitored.py \
    "$OUT/manifest-screening.jsonl" \
    --bridge bridge/target/release/tiny-bridge \
    --out "$OUT/chunk$CHUNK" \
    --resources "$OUT/chunk$CHUNK-resources.json" \
    --rows-per-lang 200 \
    --redecode-onset-ms 80 --redecode-refresh-ms 80 \
    --redecode-backoff-ms 640 --redecode-warmup-ms 800 \
    --final-beam 3 --inject-chunk-ms "$CHUNK" \
    >"$OUT/chunk$CHUNK.log" 2>&1
done
python3 - "$OUT" <<'PY'
import json,sys
from pathlib import Path
out=Path(sys.argv[1]); rows=[]
for c in [40,80,100,160,320]:
 s=json.load(open(out/f'chunk{c}/summary.json'))['overall']
 rows.append({'chunk_ms':c,'wer':s['wer'],'ttfp_onset_p50':s['ttfp_onset_p50'],'ttfp_onset_p95':s['ttfp_onset_p95'],'ttfsw_onset_p50':s['ttfsw_onset_p50'],'ttfsw_onset_p95':s['ttfsw_onset_p95'],'ttfa_p50':s['ttfa_p50'],'ttfa_p95':s['ttfa_p95'],'partials_mean':s['partials_mean'],'overflow_rows':s['overflow_rows']})
res={'note':'screening realtime-injected input delivery chunk sweep; not microphone evidence; model encoder streaming cadence unchanged','rows':rows}
(out/'chunk-sweep-summary.json').write_text(json.dumps(res,indent=2)+'\n')
print(json.dumps(res,indent=2))
PY
