# Offline extraction of low-energy teacher-blank frames in the exact ctx2/off14
# continuous feature layout. Research supervision only; no runtime teacher dependency.
import sys,json,pickle,time
from pathlib import Path
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts/diagnostics')
from build_rule_artifacts import readwav
from extract_fleurs_blanksplit22_frames import uv_detail_robust
TRACE=Path('/tmp/tiny-fleurs-teacher-traces-upstream-activations/beam1/fulltrain')
OUT='/tmp/fleurs-lowenergy-blank-frames-ctx2-off14-160k.pkl'
def ctx2(base):
 pad=np.pad(base,((2,2),(0,0)),mode='edge')
 return np.stack([np.concatenate([pad[i+j] for j in range(5)]) for i in range(len(base))],axis=0).astype(np.float32)
def one(r):
 try:
  x=json.load(open(r['prefix']+'.final.json'));base,trim_a,trim_b=uv_detail_robust(readwav(r['path']));Z=ctx2(base)
  out=[]
  events=x.get('forced_events',[]);prev=0
  for z in events:
   end=int(z['frame'])+1
   if z.get('blank') and end>prev:
    fa=max(0,int(round(prev*4-14-trim_a)));fb=min(len(Z),int(round(end*4-14-trim_a)))
    # conservative interior only; blank edges often contain lexical closures/transitions
    fa+=2;fb-=2
    if fb>fa:
     ee=base[fa:fb,13]
     keep=np.where(ee<-0.6)[0]
     if len(keep):out.append(Z[fa+keep])
   prev=end
  return np.concatenate(out,axis=0) if out else np.zeros((0,75),dtype=np.float32)
 except Exception:return np.zeros((0,75),dtype=np.float32)
def main():
 t=time.time();rows=[json.loads(x) for x in open(TRACE/'index.jsonl')]
 with Pool(8) as p:parts=p.map(one,rows,chunksize=4)
 X=np.concatenate([x for x in parts if len(x)],axis=0).astype(np.float32)
 if len(X)>160000:X=X[np.linspace(0,len(X)-1,160000).astype(int)].copy()
 pickle.dump(X,open(OUT,'wb'))
 print({'out':OUT,'shape':X.shape,'rows':len(rows),'sec':time.time()-t},flush=True)
if __name__=='__main__':main()
