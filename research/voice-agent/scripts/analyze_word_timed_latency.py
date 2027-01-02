#!/usr/bin/env python3
"""Analyze exact constructed word-boundary latency from live benchmark results.

This is sequence-approximate, not a forced aligner: a word counts as visible when its
normalized token appears near its expected ordinal position in a partial. Stable means
the token remains present in every later non-empty partial and in the final hypothesis.
Negative latencies are retained because they reveal anticipation/hallucination rather
than being silently clamped.
"""
import argparse,json,re,statistics
from pathlib import Path

def norm_tokens(s):
 return re.findall(r"[0-9A-Za-zА-Яа-яЁё]+(?:[-'][0-9A-Za-zА-Яа-яЁё]+)?",s.lower().replace('ё','е'))
def pct(xs,q):
 xs=sorted(xs)
 if not xs: return 0
 return xs[round((len(xs)-1)*q/100)]
def near_index(tokens,target,expected):
 exact=[i for i,x in enumerate(tokens) if x==target]
 if not exact: return None
 close=[i for i in exact if abs(i-expected)<=4]
 return close[0] if close else exact[0]
def present(timeline,target,expected):
 return near_index(norm_tokens(timeline),target,expected) is not None

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('manifest'); ap.add_argument('results'); ap.add_argument('--out',required=True); a=ap.parse_args()
 mans={json.loads(x)['id']:json.loads(x) for x in open(a.manifest,encoding='utf8')}
 rows=[]; all_metrics={'onset_to_first_visible':[],'end_to_first_visible':[],'end_to_stable_visible':[],'end_to_final_wall':[]}
 missing={'first_visible':0,'stable_visible':0,'words':0}
 for line in open(a.results,encoding='utf8'):
  if not line.strip(): continue
  r=json.loads(line); m=mans.get(r['id'])
  if not m or not m.get('word_times'): continue
  timeline=r.get('partial_timeline') or []
  final=norm_tokens(r.get('hyp',''))
  words=[]
  for ix,w in enumerate(m['word_times']):
   target=w['word']; missing['words']+=1
   first=None
   for p in timeline:
    if present(p.get('text',''),target,expected=ix): first=p; break
   stable=None
   if first and near_index(final,target,ix) is not None:
    for pi,p in enumerate(timeline):
     if not present(p.get('text',''),target,ix): continue
     ok=True
     for later in timeline[pi+1:]:
      if later.get('text','').strip() and not present(later.get('text',''),target,ix): ok=False; break
     if ok: stable=p; break
   vals={}
   if first:
    vals['onset_to_first_visible']=first['t']-w['start']; vals['end_to_first_visible']=first['t']-w['end']
   else: missing['first_visible']+=1
   if stable: vals['end_to_stable_visible']=stable['t']-w['end']
   else: missing['stable_visible']+=1
   vals['end_to_final_wall']=r.get('time_to_final_wall',0)-w['end']
   for k,v in vals.items(): all_metrics[k].append(v)
   words.append({'word':target,'ref_start':w['start'],'ref_end':w['end'],**vals})
  rows.append({'id':r['id'],'split':m.get('split'),'variant':m.get('variant'),'bucket':m.get('bucket'),'duration':m.get('duration'),'wer':r.get('wer'),'words':words,'partials':r.get('partials'),'partial_edit_mean':r.get('partial_edit_mean'),'time_to_final_after_input_wall':r.get('time_to_final_after_input_wall')})
 def agg(xs):
  return {'n':len(xs),'mean':statistics.mean(xs) if xs else 0,'p50':pct(xs,50),'p95':pct(xs,95),'min':min(xs) if xs else 0,'max':max(xs) if xs else 0}
 out={'rows':len(rows),'method':'exact constructed word boundaries; normalized-token approximate sequence visibility; stable means survives all later non-empty partials and final hypothesis; signed latencies retained','missing':missing,'overall':{k:agg(v) for k,v in all_metrics.items()},'by_variant':{},'by_split':{},'rows_detail':rows}
 for group,key in [('by_variant','variant'),('by_split','split')]:
  vals={}
  for row in rows:
   vals.setdefault(row.get(key),{k:[] for k in all_metrics})
   for wd in row['words']:
    for k in all_metrics:
     if k in wd: vals[row.get(key)][k].append(wd[k])
  out[group]={name:{k:agg(v) for k,v in metrics.items()} for name,metrics in vals.items()}
 Path(a.out).parent.mkdir(parents=True,exist_ok=True); Path(a.out).write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({'rows':len(rows),'overall':out['overall'],'missing':missing},indent=2))
if __name__=='__main__': main()
