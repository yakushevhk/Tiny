#!/usr/bin/env python3
"""Alternating baseline/candidate file inference measurements for pool tuning."""
import json,os,statistics,subprocess,sys,tempfile
from pathlib import Path

def pct(xs,p):
 xs=sorted(xs); k=(len(xs)-1)*p/100; lo=int(k); hi=min(lo+1,len(xs)-1); f=k-lo
 return xs[lo]*(1-f)+xs[hi]*f

def summarize(rows):
 out={}
 for key in ['wall_s','cpu_s','rtf','rss_end_kib']:
  vals=[r[key] for r in rows]
  out[key]={'mean':statistics.mean(vals),'p50':pct(vals,50),'p95':pct(vals,95),'min':min(vals),'max':max(vals)}
 out['hashes']=sorted(set(r['output_sha256'] for r in rows))
 return out

def run_one(case,env,tmp):
 out=tmp/f'{case}.json'
 cmd=[sys.executable,'research/runtime-opt/scripts/thread_sweep.py','--reps','1','--threads','4','--out',str(out)]
 cp=subprocess.run(cmd,cwd=Path.cwd(),env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=30)
 if cp.returncode: raise RuntimeError((case,cp.returncode))
 d=json.loads(out.read_text()); row=d['thread_rows'][0]['rows'][0]
 return row

def main():
 reps=int(os.environ.get('INTERLEAVE_REPS','30'))
 base=os.environ.copy()
 for k in ['TINYASR_MIN_WORK','TINYASR_TASKS_PER_THREAD','TINYASR_SPIN_NS']: base.pop(k,None)
 cand=base.copy(); cand.update({'TINYASR_MIN_WORK':'1048576','TINYASR_TASKS_PER_THREAD':'2','TINYASR_SPIN_NS':'0'})
 rows={'baseline':[],'candidate':[]}
 with tempfile.TemporaryDirectory() as td:
  tmp=Path(td)
  for i in range(reps):
   # Reverse order on alternating iterations to reduce thermal/cache-order bias.
   order=[('baseline',base),('candidate',cand)] if i%2==0 else [('candidate',cand),('baseline',base)]
   for case,env in order:
    row=run_one(f'{case}-{i}',env,tmp); row['iteration']=i; rows[case].append(row)
   print(f'{i+1}/{reps}',flush=True)
 diffs=[]
 for b,c in zip(rows['baseline'],rows['candidate']): diffs.append({'wall_delta':c['wall_s']-b['wall_s'],'cpu_delta':c['cpu_s']-b['cpu_s'],'wall_ratio':c['wall_s']/b['wall_s'],'cpu_ratio':c['cpu_s']/b['cpu_s']})
 out={'reps':reps,'baseline':summarize(rows['baseline']),'candidate':summarize(rows['candidate']),'paired':{
  'wall_delta_mean':statistics.mean(x['wall_delta'] for x in diffs),'cpu_delta_mean':statistics.mean(x['cpu_delta'] for x in diffs),
  'wall_ratio_mean':statistics.mean(x['wall_ratio'] for x in diffs),'cpu_ratio_mean':statistics.mean(x['cpu_ratio'] for x in diffs),
  'wall_ratio_median':pct([x['wall_ratio'] for x in diffs],50),'cpu_ratio_median':pct([x['cpu_ratio'] for x in diffs],50),
  'same_output_hashes':rows['baseline'][0]['output_sha256']==rows['candidate'][0]['output_sha256'] and len(set(r['output_sha256'] for r in rows['baseline']+rows['candidate']))==1,
 },'rows':rows,'pair_rows':diffs,'config':{'candidate':{'TINYASR_MIN_WORK':'1048576','TINYASR_TASKS_PER_THREAD':'2','TINYASR_SPIN_NS':'0'}}}
 p=Path('research/runtime-opt/results/thread-pool-interleaved.json'); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps(out['paired'],indent=2))
 print('baseline',json.dumps(out['baseline'],indent=2)[:600]); print('candidate',json.dumps(out['candidate'],indent=2)[:600])
if __name__=='__main__': main()
