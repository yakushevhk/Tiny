#!/usr/bin/env python3
"""Add CER/digit/proper-name quality slices to live benchmark results."""
import argparse,json,statistics,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'scripts'))
from benchmark_file import words, digit_stats, proper_stats, norm_join

def lev(a,b):
 if len(a)<len(b): a,b=b,a
 prev=list(range(len(b)+1))
 for i,x in enumerate(a,1):
  cur=[i]
  for j,y in enumerate(b,1): cur.append(min(prev[j]+1,cur[-1]+1,prev[j-1]+(x!=y)))
  prev=cur
 return prev[-1]

def agg(rs):
 return {'n':len(rs),'wer':sum(r['wer'] for r in rs)/max(1,len(rs)),'cer':sum(r['cer'] for r in rs)/max(1,len(rs)),'digit_accuracy':sum(r['digit_exact'] for r in rs)/max(1,sum(r['digit_ref'] for r in rs)),'digit_content_accuracy':statistics.mean([r['digit_content_accuracy'] for r in rs if r.get('digit_content_accuracy') is not None]) if any(r.get('digit_content_accuracy') is not None for r in rs) else None,'proper_name_accuracy':sum(r['proper_exact'] for r in rs)/max(1,sum(r['proper_ref'] for r in rs)),'proper_ref':sum(r['proper_ref'] for r in rs),'proper_exact':sum(r['proper_exact'] for r in rs)}

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('manifest'); ap.add_argument('results'); ap.add_argument('--out',required=True); a=ap.parse_args()
 mans={json.loads(x)['id']:json.loads(x) for x in open(a.manifest,encoding='utf8')}
 rows=[]
 for line in open(a.results,encoding='utf8'):
  r=json.loads(line); m=mans.get(r['id'],{})
  ref=m.get('ref',r.get('ref','')); hyp=r.get('hyp','')
  r['cer']=lev(list(norm_join(ref)),list(norm_join(hyp)))/max(1,len(list(norm_join(ref))))
  r.update(digit_stats(ref,hyp)); r.update(proper_stats(m,hyp)); rows.append(r)
 speech=[r for r in rows if r.get('bucket')!='non-speech control']
 out={'rows':len(rows),'overall':agg(speech),'by_variant':{k:agg([r for r in speech if r.get('variant')==k]) for k in sorted({r.get('variant') for r in speech})},'by_bucket':{k:agg([r for r in speech if r.get('bucket')==k]) for k in sorted({r.get('bucket') for r in speech})},'normalization':'same primary normalization as benchmark_file: lowercase, ё→е, punctuation stripped; exact digits compare raw digit substrings; digit-content ignores grouping/spacing'}
 Path(a.out).parent.mkdir(parents=True,exist_ok=True); Path(a.out).write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(out['overall'],indent=2))
if __name__=='__main__': main()
