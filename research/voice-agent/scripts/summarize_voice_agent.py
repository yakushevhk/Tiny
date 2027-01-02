#!/usr/bin/env python3
"""Summarize copied voice-agent raw artifacts into stable machine-readable Markdown rows."""
import argparse,json
from pathlib import Path

def load(p): return json.loads(Path(p).read_text())
def rows_jsonl(p): return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def pct(xs,p):
 xs=sorted(xs)
 if not xs: return 0.0
 k=(len(xs)-1)*p/100; lo=int(k); hi=min(len(xs)-1,lo+1); frac=k-lo
 return xs[lo]*(1-frac)+xs[hi]*frac

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('results'); a=ap.parse_args(); root=Path(a.results)
 out={}
 for name in ['final-live-baseline','final-live-candidate','file-dev','nonspeech-file-plain','nonspeech-file-dict','nonspeech-live']:
  p=root/name/'summary.json'
  if p.exists(): out[name]=load(p)
 for name in ['final-live-paired','final-live-quality-paired']:
  p=root/f'{name}.json'
  if p.exists(): out[name]=load(p)
 for name in ['bridge-stress.json','startup-idle.json','soak30-lowcpu.json','final-live-baseline-resources.json','final-live-candidate-resources.json','binary-provenance.json','pareto-screening.json','vosk-streaming-reference.jsonl.summary.json','final-voice-verdict.json','final-voice-gates-print.json']:
  p=root/name
  if p.exists(): out[name.replace('.json','')]=load(p)
 # Per-variant live table from raw rows, including punctuation/entity-independent WER and latency.
 variants={}
 for label in ['final-live-baseline','final-live-candidate']:
  p=root/label/'results.jsonl'
  if not p.exists(): continue
  rows=rows_jsonl(p)
  for v in sorted({r.get('variant','') for r in rows}):
   z=[r for r in rows if r.get('variant','')==v]
   variants.setdefault(v,{})[label]={
    'n':len(z),'wer':sum(r.get('wer',0) for r in z)/max(1,len(z)),
    'ttfp_p95':pct([r.get('time_to_first_partial_wall',0) for r in z],95),
    'ttfp_onset_p95':pct([r.get('time_to_first_partial_after_onset_wall',0) for r in z],95),
    'ttfa_p95':pct([r.get('time_to_final_after_input_wall',0) for r in z],95),
    'first_missing':sum(bool(r.get('first_missing')) for r in z),'last_missing':sum(bool(r.get('last_missing')) for r in z),
    'overflow_rows':sum(r.get('overflow_events',0)>0 for r in z)}
 out['by_variant']=variants
 (root/'voice-agent-summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({'wrote':str(root/'voice-agent-summary.json'),'sections':sorted(out)},indent=2))
if __name__=='__main__': main()
