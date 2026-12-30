#!/usr/bin/env python3
"""Paired live-latency comparison for benchmark_live_injected.py result files."""
import argparse,json,random,statistics

def load(p):
 return {r['id']:r for r in map(json.loads,open(p,encoding='utf8')) if not r.get('error')}

def mean(xs):
 xs=list(xs); return sum(xs)/len(xs) if xs else 0.0

def boot(diffs,boot=2000,seed=7):
 rng=random.Random(seed); vals=[]
 for _ in range(boot): vals.append(mean(rng.choice(diffs) for _ in range(len(diffs))))
 vals.sort(); return [vals[int(.025*len(vals))],vals[int(.975*len(vals))-1]]

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('baseline'); ap.add_argument('candidate'); a=ap.parse_args()
 x,y=load(a.baseline),load(a.candidate); ids=sorted(set(x)&set(y)); pairs=[(x[i],y[i]) for i in ids]
 metrics={'wer':'wer','ttfp':'time_to_first_partial_wall','ttfa':'time_to_final_after_input_wall','partials':'partials','partial_edits':'partial_edit_total'}
 out={'paired_rows':len(pairs),'hypotheses_identical':sum(b.get('hyp','')==c.get('hyp','') for b,c in pairs),'metrics':{}}
 for name,key in metrics.items():
  diffs=[c.get(key,0)-b.get(key,0) for b,c in pairs]
  out['metrics'][name]={'baseline_mean':mean(b.get(key,0) for b,c in pairs),'candidate_mean':mean(c.get(key,0) for b,c in pairs),'delta_candidate_minus_baseline':mean(diffs),'delta_ci95':boot(diffs),'better':sum(d<0 for d in diffs),'worse':sum(d>0 for d in diffs),'same':sum(d==0 for d in diffs)}
 print(json.dumps(out,indent=2))
if __name__=='__main__': main()
