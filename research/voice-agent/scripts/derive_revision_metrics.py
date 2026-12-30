#!/usr/bin/env python3
"""Backfill revision-rate fields for live results produced before the metric existed.

Definition: partial edit total is the sum of word-Levenshtein distances between
consecutive non-empty partials. Rates are edits per final recognized word and edits
per input audio minute. This does not change recognition or latency values.
"""
import argparse,json,re,statistics
from pathlib import Path

def metric_words(s): return re.findall(r"[0-9A-Za-zА-Яа-яЁё]+(?:[-'][0-9A-Za-zА-Яа-яЁё]+)?",s.lower().replace('ё','е'))
def pct(xs,q):
 xs=sorted(xs)
 if not xs: return 0
 return xs[round((len(xs)-1)*q/100)]
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('results'); ap.add_argument('--out'); a=ap.parse_args()
 rows=[]
 for line in open(a.results,encoding='utf8'):
  if not line.strip(): continue
  r=json.loads(line); et=r.get('partial_edit_total',0); hw=metric_words(r.get('hyp',''))
  r['partial_revision_per_final_word']=et/max(1,len(hw))
  r['partial_revision_per_audio_minute']=et/max(.001,r.get('duration',0)/60.0)
  rows.append(r)
 text=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
 out=a.out or a.results; Path(out).write_text(text)
 vals=[r['partial_revision_per_audio_minute'] for r in rows]
 print(json.dumps({'rows':len(rows),'revision_per_audio_minute_mean':statistics.mean(vals) if vals else 0,'p50':pct(vals,50),'p95':pct(vals,95)},indent=2))
if __name__=='__main__': main()
