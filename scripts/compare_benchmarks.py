#!/usr/bin/env python3
"""Paired bootstrap comparison of two benchmark_file.py result sets."""
import argparse, json, random
from collections import defaultdict

def load(p,strip=""):
 rows={}
 for r in map(json.loads,open(p,encoding="utf8")):
  key=r["id"]
  if strip and key.endswith(strip): key=key[:-len(strip)]
  rows[key]=r
 return rows

def mean(xs):
 xs=list(xs)
 return sum(xs)/len(xs) if xs else 0.0

def main():
 ap=argparse.ArgumentParser(); ap.add_argument("baseline"); ap.add_argument("candidate"); ap.add_argument("--boot",type=int,default=2000); ap.add_argument("--seed",type=int,default=7); ap.add_argument("--baseline-strip",default=""); ap.add_argument("--candidate-strip",default=""); a=ap.parse_args()
 x,y=load(a.baseline,a.baseline_strip),load(a.candidate,a.candidate_strip); ids=sorted(set(x)&set(y))
 pairs=[(x[i],y[i]) for i in ids if not x[i].get("error") and not y[i].get("error")]
 diffs=[b["wer"]-c["wer"] for c,b in pairs] # positive means candidate is worse than baseline
 rng=random.Random(a.seed); vals=[]
 for _ in range(a.boot):
  vals.append(mean([rng.choice(diffs) for _ in range(len(diffs))]))
 vals.sort(); ci=(vals[int(.025*len(vals))],vals[int(.975*len(vals))-1])
 by=defaultdict(list)
 for c,b in pairs: by[(c["lang"],c["bucket"],c["variant"])].append(b["wer"]-c["wer"])
 out={
  "paired_ids":len(ids),"valid_pairs":len(pairs),
  "baseline_wer":mean(c["wer"] for c,b in pairs),"candidate_wer":mean(b["wer"] for c,b in pairs),
  "wer_delta_candidate_minus_baseline":mean(diffs),"wer_delta_ci95":ci,
  "better":sum(d<0 for d in diffs),"worse":sum(d>0 for d in diffs),"same":sum(d==0 for d in diffs),
  "by_bucket":{"|".join(k):{"n":len(v),"wer_delta":mean(v)} for k,v in sorted(by.items())}
 }
 print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=="__main__": main()
