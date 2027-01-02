#!/usr/bin/env python3
"""Entity precision/recall, digit and negative-control evaluation for dictionary benchmark pairs."""
import argparse,json,re,random
from collections import Counter

def norm(s): return re.sub(r"[^\w]+"," ",s.lower().replace("ё","е"),flags=re.UNICODE).strip()
def contains(text,phrase):
 n=norm(phrase); return bool(n) and n in norm(text)
def mean(xs):
 xs=list(xs); return sum(xs)/len(xs) if xs else 0.0
def boot(diffs,boot=2000,seed=7):
 rng=random.Random(seed); vals=[]
 if not diffs: return [0,0]
 for _ in range(boot): vals.append(mean(rng.choice(diffs) for _ in range(len(diffs))))
 vals.sort(); return [vals[int(.025*len(vals))],vals[int(.975*len(vals))-1]]
def load(p): return {r['id']:r for r in map(json.loads,open(p,encoding='utf8'))}
NUM_RE=re.compile(r"\d+(?:[\.,]\d+)?")
def digit_content(ref,hyp):
 rd=re.sub(r"\D","",ref); hd=re.sub(r"\D","",hyp)
 if not rd: return None
 # Levenshtein over digit characters, matching scripts/benchmark_file.py.
 a,b=list(rd),list(hd)
 if len(a)<len(b): a,b=b,a
 prev=list(range(len(b)+1))
 for i,x in enumerate(a,1):
  cur=[i]
  for j,y in enumerate(b,1): cur.append(min(prev[j]+1,cur[-1]+1,prev[j-1]+(x!=y)))
  prev=cur
 return max(0.0,1.0-prev[-1]/len(rd))

def entity_stats(rows,targets):
 tp=fp=fn=0
 for r in rows:
  speech=r.get('bucket')!='non-speech control'
  for t in targets:
   inref=contains(r.get('ref',''),t); inhyp=contains(r.get('hyp',''),t)
   if speech and inref and inhyp: tp+=1
   elif speech and inref and not inhyp: fn+=1
   elif inhyp and not inref: fp+=1
 return {'tp':tp,'fp':fp,'fn':fn,'precision':tp/max(1,tp+fp),'recall':tp/max(1,tp+fn)}
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('baseline'); ap.add_argument('candidate'); ap.add_argument('--targets',required=True); a=ap.parse_args()
 targets=[x.strip() for x in a.targets.split(',') if x.strip()]
 x,y=load(a.baseline),load(a.candidate); ids=sorted(set(x)&set(y)); pairs=[(x[i],y[i]) for i in ids]
 out={'paired_rows':len(pairs),'targets':targets,
      'baseline_entities':entity_stats([b for b,c in pairs],targets),'candidate_entities':entity_stats([c for b,c in pairs],targets)}
 for key in ['wer','cer']:
  diffs=[c.get(key,0)-b.get(key,0) for b,c in pairs]
  out[key]={'baseline':mean(b.get(key,0) for b,c in pairs),'candidate':mean(c.get(key,0) for b,c in pairs),'delta':mean(diffs),'delta_ci95':boot(diffs),'better':sum(d<0 for d in diffs),'worse':sum(d>0 for d in diffs),'same':sum(d==0 for d in diffs)}
 # Digit counts use aggregate exact matches and mean content accuracy where present.
 for label,rows in [('baseline',[b for b,c in pairs]),('candidate',[c for b,c in pairs])]:
  dr=sum(r.get('digit_ref',0) for r in rows); de=sum(r.get('digit_exact',0) for r in rows)
  vals=[r.get('digit_content_accuracy') if r.get('digit_content_accuracy') is not None else digit_content(r.get('ref',''),r.get('hyp','')) for r in rows]
  vals=[v for v in vals if v is not None]
  out.setdefault('digits',{})[label]={'exact_accuracy':de/max(1,dr),'digit_ref':dr,'digit_exact':de,'content_accuracy':mean(vals) if vals else None}
 neg={'baseline':[], 'candidate':[]}
 for b,c in pairs:
  if b.get('bucket')=='non-speech control': neg['baseline'].append(b.get('hyp','')); neg['candidate'].append(c.get('hyp',''))
 out['negative_controls']={'rows':len(neg['baseline']),'baseline_nonempty':sum(bool(x.strip()) for x in neg['baseline']),'candidate_nonempty':sum(bool(x.strip()) for x in neg['candidate']),'candidate_hypotheses':neg['candidate']}
 dc=[]
 for b,c in pairs:
  bv=b.get('digit_content_accuracy') if b.get('digit_content_accuracy') is not None else digit_content(b.get('ref',''),b.get('hyp',''))
  cv=c.get('digit_content_accuracy') if c.get('digit_content_accuracy') is not None else digit_content(c.get('ref',''),c.get('hyp',''))
  if bv is not None and cv is not None: dc.append(cv-bv)
 out['digits']['paired_content']={'rows':len(dc),'delta':mean(dc),'delta_ci95':boot(dc),'better':sum(d>0 for d in dc),'worse':sum(d<0 for d in dc),'same':sum(d==0 for d in dc)}
 by={}
 for b,c in pairs:
  k='|'.join([b.get('lang',''),b.get('bucket',''),b.get('variant','')]); by.setdefault(k,[]).append((b,c))
 out['by_bucket']={}
 for k,ps in sorted(by.items()):
  d=[c.get('wer',0)-b.get('wer',0) for b,c in ps]
  out['by_bucket'][k]={'n':len(ps),'wer_delta':mean(d),'ci95':boot(d)}
 print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
