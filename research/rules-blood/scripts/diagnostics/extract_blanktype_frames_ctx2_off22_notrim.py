# Offline extraction of teacher-blank frames split into low-energy silence-like
# and high-energy transition/reduced-articulation classes. Uses corrected TDT
# frame+duration timeline and ctx2/off22 continuous feature alignment.
import sys,json,pickle,time
from pathlib import Path
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts/diagnostics')
from build_rule_artifacts import readwav
from msc_features import frames_from_pcm,cmvn,CEP
import os
def speech_segment_robust(feat,rel=float(os.environ.get("TRIMREL","1e-9")),pad=6,min_frames=4,q=0.98):
 if len(feat)==0:return feat,0,0
 e=feat[:,CEP];ref=float(np.quantile(e,q));ids=np.where(e>=ref+np.log(rel))[0]
 if len(ids)==0:return feat,0,len(feat)
 a=max(0,int(ids[0])-pad);b=min(len(feat),int(ids[-1])+pad+1)
 if b-a<min_frames:
  c=(a+b)//2;a=max(0,c-min_frames//2);b=min(len(feat),a+min_frames)
 return feat[a:b],a,b
def uv_detail_robust(x):
 raw=frames_from_pcm(x);tr,a,b=speech_segment_robust(raw)
 if os.environ.get('SPEECHNORM','0')!='0':
  e0=tr[:,13].astype(float);thr=np.quantile(e0,float(os.environ.get('SNORMQ','0.6')));amask=e0>=thr
  if amask.sum()<8:amask=np.ones(len(tr),dtype=bool)
  cep0=tr[:,:CEP].astype(float);mu=cep0[amask].mean(0);sd2=cep0[amask].std(0)+1e-6
  base=(cep0-mu)/sd2
  w=np.array([1.0]*5+[0.55]*8)[:CEP];cep=base*w
  zc=tr[:,14].astype(float)
  e=(e0-e0[amask].mean())/(e0[amask].std()+1e-6);e=np.maximum(e,float(os.environ.get('SNORMFLOOR','-3')))
  zc=(zc-zc[amask].mean())/(zc[amask].std()+1e-6);zc=np.maximum(zc,-3.0)
  return np.concatenate([cep,(0.5*e)[:,None],(0.5*zc)[:,None]],axis=1),a,b
 z=cmvn(tr)[:,:CEP];sd=z.std(axis=0)+1e-6;base=z/sd
 w=np.array([1.0]*5+[0.55]*8);cep=base[:,:13]*w
 e=tr[:,CEP].astype(float);zc=tr[:,CEP+1].astype(float)
 e=(e-e.mean())/(e.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
 return np.concatenate([cep,(0.5*e)[:,None],(0.5*zc)[:,None]],axis=1),a,b
TRACE=Path('/tmp/tiny-fleurs-teacher-traces-upstream-activations/beam1/fulltrain')
def ctx2(base):
 pad=np.pad(base,((2,2),(0,0)),mode='edge')
 return np.stack([np.concatenate([pad[i+j] for j in range(5)]) for i in range(len(base))],axis=0).astype(np.float32)
def one(r):
 try:
  x=json.load(open(r['prefix']+'.final.json'));base,trim_a,trim_b=uv_detail_robust(readwav(r['path']));Z=ctx2(base)
  ev=x.get('forced_events',[]);low=[];high=[]
  for z in ev:
   if not z.get('blank'):continue
   aa=int(z['frame']);bb=aa+int(z.get('duration',1))
   fa=max(0,int(round(aa*4-22-trim_a)));fb=min(len(Z),int(round(bb*4-22-trim_a)))
   fa+=2;fb-=2
   if fb<=fa:continue
   ee=base[fa:fb,13]
   li=np.where(ee<-0.6)[0];hi=np.where(ee>=-0.6)[0]
   if len(li):low.append(Z[fa+li])
   if len(hi):high.append(Z[fa+hi])
  lo=np.concatenate(low,axis=0) if low else np.zeros((0,75),dtype=np.float32)
  hi=np.concatenate(high,axis=0) if high else np.zeros((0,75),dtype=np.float32)
  return lo,hi
 except Exception:return np.zeros((0,75),dtype=np.float32),np.zeros((0,75),dtype=np.float32)
def cap(X,n):
 return X[np.linspace(0,len(X)-1,n).astype(int)].copy() if len(X)>n else X
def main():
 t=time.time();rows=[json.loads(x) for x in open(TRACE/'index.jsonl')]
 with Pool(6) as p:parts=p.map(one,rows,chunksize=5)
 lo=np.concatenate([a for a,b in parts if len(a)],axis=0);hi=np.concatenate([b for a,b in parts if len(b)],axis=0)
 lo=cap(lo,120000);hi=cap(hi,160000)
 out=os.environ.get('OUT','/tmp/fleurs-blanktype-frames-ctx2-off22exactdur-notrim.pkl');pickle.dump({'low':lo,'high':hi,'provenance':'corrected TDT frame+duration teacher blank interiors; ctx2/off22; energy split -0.6; CC-BY-4.0 train only'},open(out,'wb'))
 print({'out':out,'low':lo.shape,'high':hi.shape,'rows':len(rows),'sec':time.time()-t},flush=True)
if __name__=='__main__':main()
