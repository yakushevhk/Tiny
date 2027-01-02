# Offline extraction of exact teacher-blank inter-word transition frames and
# matched non-transition speech frames. Uses TDT frame+duration semantics.
# Research supervision only; no runtime teacher dependency.
import sys,json,pickle,time
from pathlib import Path
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts/diagnostics')
from build_rule_artifacts import readwav
from extract_fleurs_blanksplit22_frames import uv_detail_robust
TRACE=Path('/tmp/tiny-fleurs-teacher-traces-upstream-activations/beam1/fulltrain')
OUT='/tmp/fleurs-interword-transition-frames-ctx2-off22dur.pkl'
OFFSET=float(__import__('os').environ.get('OFFSET','22'))
def ctx2(base):
 pad=np.pad(base,((2,2),(0,0)),mode='edge')
 return np.stack([np.concatenate([pad[i+j] for j in range(5)]) for i in range(len(base))],axis=0).astype(np.float32)
def span(z):
 a=int(z['frame']);return a,a+int(z.get('duration',1))
def one(r):
 try:
  x=json.load(open(r['prefix']+'.final.json'));base,trim_a,trim_b=uv_detail_robust(readwav(r['path']));Z=ctx2(base)
  events=x.get('forced_events',[])
  nonblank=[i for i,z in enumerate(events) if not z.get('blank')]
  pos=[];neg=[]
  def add(arr,ea,eb,stride=1):
   fa=max(0,int(round(ea*4-OFFSET-trim_a)));fb=min(len(Z),int(round(eb*4-OFFSET-trim_a)))
   if fb>fa:arr.append(Z[fa:fb:stride].copy())
  for zi,z in enumerate(events):
   ea,eb=span(z)
   if z.get('blank'):
    nxt=None
    for nj in range(zi+1,len(events)):
     if not events[nj].get('blank'):nxt=events[nj];break
    if nxt is not None and str(nxt.get('piece','')).startswith('▁'):
     add(pos,ea,eb)
    else:
     add(neg,ea,eb,2)
   else:
    add(neg,ea,eb,2)
  p=np.concatenate(pos,axis=0) if pos else np.zeros((0,75),dtype=np.float32)
  n=np.concatenate(neg,axis=0) if neg else np.zeros((0,75),dtype=np.float32)
  return p,n,{'id':r['id'],'speaker_id':r['speaker_id'],'pos':len(p),'neg':len(n)}
 except Exception as e:
  return np.zeros((0,75),dtype=np.float32),np.zeros((0,75),dtype=np.float32),{'id':r.get('id','?'),'error':repr(e)}
def main():
 t=time.time();rows=[json.loads(x) for x in open(TRACE/'index.jsonl')]
 with Pool(8) as pool:parts=pool.map(one,rows,chunksize=4)
 P=np.concatenate([x[0] for x in parts if len(x[0])],axis=0).astype(np.float32)
 N=np.concatenate([x[1] for x in parts if len(x[1])],axis=0).astype(np.float32)
 cap=int(__import__('os').environ.get('CAP','240000'))
 if len(P)>cap:P=P[np.linspace(0,len(P)-1,cap).astype(int)].copy()
 if len(N)>cap:N=N[np.linspace(0,len(N)-1,cap).astype(int)].copy()
 obj={'pos':P,'neg':N,'diagnostics':[x[2] for x in parts],'format':'tiny-fleurs-interword-transition-frames-v1','provenance':{'trace':str(TRACE),'rows':len(rows),'offset':OFFSET,'rule':'positive blank events whose next nonblank piece starts word-initial U+2581; negatives are nonblank speech plus other blanks; exact TDT frame+duration intervals','license':'CC-BY-4.0','teacher':'offline instrumented TinyASR only; no runtime dependency'}}
 pickle.dump(obj,open(OUT,'wb'))
 print({'out':OUT,'pos':P.shape,'neg':N.shape,'rows':len(rows),'errors':sum('error' in x[2] for x in parts),'sec':time.time()-t},flush=True)
if __name__=='__main__':main()
