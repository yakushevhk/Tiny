#!/usr/bin/env python3
"""Paired comparison of fleurs_eval.py result files with clip-level bootstrap."""
import argparse,json,random
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('results');p.add_argument('--baseline');p.add_argument('--boot',type=int,default=10000)
 a=p.parse_args();x=json.load(open(a.results));models=list(x);base=a.baseline or models[0]
 print('baseline',base)
 br={r['id']:r for r in x[base]['rows'] if 'error' not in r}
 for m in models:
  if m==base:continue
  mr={r['id']:r for r in x[m]['rows'] if 'error' not in r}
  ids=sorted(set(br)&set(mr));diff=[mr[i]['errors']-br[i]['errors'] for i in ids];words=sum(br[i]['ref_words'] for i in ids)
  raw=sum(diff)/words
  boots=[]
  random.seed(1)
  for _ in range(a.boot):
   s=sum(random.choice(diff) for _ in diff)/words
   boots.append(s)
  boots.sort()
  print(m,'delta_errors',sum(diff),'delta_wer',raw,'ci95',boots[int(.025*len(boots))],boots[int(.975*len(boots))],'better_clips',sum(d<0 for d in diff),'worse_clips',sum(d>0 for d in diff),'same',sum(d==0 for d in diff))
if __name__=='__main__':main()
