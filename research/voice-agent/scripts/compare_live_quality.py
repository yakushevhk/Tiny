#!/usr/bin/env python3
"""Paired row-level quality comparison for two live result JSONL files."""
import argparse,json,random,statistics,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'scripts'))
from benchmark_file import digit_stats, proper_stats, norm_join

def lev(a,b):
 if len(a)<len(b): a,b=b,a
 prev=list(range(len(b)+1))
 for i,x in enumerate(a,1):
  cur=[i]
  for j,y in enumerate(b,1): cur.append(min(prev[j]+1,cur[-1]+1,prev[j-1]+(x!=y)))
  prev=cur
 return prev[-1]

def load(p):
 return {json.loads(x)['id']:json.loads(x) for x in open(p,encoding='utf8') if x.strip()}
def mean(xs):
 xs=list(xs); return sum(xs)/len(xs) if xs else 0.0
def boot(diffs,seed=42,n=2000):
 if not diffs: return [0.0,0.0]
 rnd=random.Random(seed); means=[]
 for _ in range(n): means.append(mean([rnd.choice(diffs) for _ in diffs]))
 means.sort(); return [means[int(.025*n)],means[int(.975*n)]]
def enrich(rows,manifest):
 mans={json.loads(x)['id']:json.loads(x) for x in open(manifest,encoding='utf8')}
 for r in rows.values():
  m=mans.get(r['id'],{}); ref=m.get('ref',r.get('ref','')); hyp=r.get('hyp','')
  r['cer']=lev(list(norm_join(ref)),list(norm_join(hyp)))/max(1,len(list(norm_join(ref))))
  r.update(digit_stats(ref,hyp)); r.update(proper_stats(m,hyp))
 return rows

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('manifest'); ap.add_argument('baseline'); ap.add_argument('candidate'); a=ap.parse_args()
 b=enrich(load(a.baseline),a.manifest); c=enrich(load(a.candidate),a.manifest); ids=sorted(set(b)&set(c))
 out={'paired_rows':len(ids),'hypotheses_identical':sum(b[i].get('hyp','')==c[i].get('hyp','') for i in ids),'metrics':{}}
 for key in ['wer','cer']:
  diffs=[c[i].get(key,0)-b[i].get(key,0) for i in ids]
  out['metrics'][key]={'baseline_mean':mean(b[i].get(key,0) for i in ids),'candidate_mean':mean(c[i].get(key,0) for i in ids),'delta_candidate_minus_baseline':mean(diffs),'delta_ci95':boot(diffs),'better':sum(d<0 for d in diffs),'worse':sum(d>0 for d in diffs),'same':sum(d==0 for d in diffs)}
 # Digit-content rows exist only for digit-containing references; pair rows where both are present.
 dids=[i for i in ids if b[i].get('digit_content_accuracy') is not None and c[i].get('digit_content_accuracy') is not None]
 diffs=[c[i]['digit_content_accuracy']-b[i]['digit_content_accuracy'] for i in dids]
 out['metrics']['digit_content_accuracy']={'paired_digit_rows':len(dids),'baseline_mean':mean(b[i]['digit_content_accuracy'] for i in dids),'candidate_mean':mean(c[i]['digit_content_accuracy'] for i in dids),'delta_candidate_minus_baseline':mean(diffs),'delta_ci95':boot(diffs),'better':sum(d<0 for d in diffs),'worse':sum(d>0 for d in diffs),'same':sum(d==0 for d in diffs)}
 for key in ['digit_exact','proper_exact']:
  # Binary/count-like row metrics: report totals exactly plus mean paired row delta.
  diffs=[c[i].get(key,0)-b[i].get(key,0) for i in ids]
  out['metrics'][key]={'baseline_total':sum(b[i].get(key,0) for i in ids),'candidate_total':sum(c[i].get(key,0) for i in ids),'baseline_ref_total':sum(b[i].get('digit_ref' if key=='digit_exact' else 'proper_ref',0) for i in ids),'candidate_ref_total':sum(c[i].get('digit_ref' if key=='digit_exact' else 'proper_ref',0) for i in ids),'delta_rows_mean':mean(diffs),'delta_rows_ci95':boot(diffs),'better':sum(d>0 for d in diffs),'worse':sum(d<0 for d in diffs),'same':sum(d==0 for d in diffs)}
 print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
