# Compact low-energy/non-speech filler trained from robust-trimmed upstream FLEURS rows.
import sys,json,pickle,time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from build_rule_artifacts import readwav
from msc_features import frames_from_pcm,cmvn,CEP
from test_neighbor_oracle_competition import intervals
from sklearn.cluster import MiniBatchKMeans

def speech_segment_robust(feat,rel=0.02,pad=6,min_frames=4,q=0.98):
 if len(feat)==0:return feat,0,0
 e=feat[:,CEP];ref=float(np.quantile(e,q));ids=np.where(e>=ref+np.log(rel))[0]
 if len(ids)==0:return feat,0,len(feat)
 a=max(0,int(ids[0])-pad);b=min(len(feat),int(ids[-1])+pad+1)
 if b-a<min_frames:
  c=(a+b)//2;a=max(0,c-min_frames//2);b=min(len(feat),a+min_frames)
 return feat[a:b],a,b

def feat_base(x):
 raw=frames_from_pcm(x);tr,ta,tb=speech_segment_robust(raw)
 z=cmvn(tr)[:,:CEP];sd=z.std(axis=0)+1e-6;base=z/sd
 w=np.array([1.0]*5+[0.55]*8);cep=base[:,:13]*w
 e=tr[:,CEP].astype(float);zc=tr[:,CEP+1].astype(float)
 e=(e-e.mean())/(e.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
 return np.concatenate([cep,(0.5*e)[:,None],(0.5*zc)[:,None]],axis=1),ta

def ctx6(base):
 pad=np.pad(base,((6,6),(0,0)),mode='edge')
 return np.stack([np.concatenate([pad[i+j] for j in range(13)]) for i in range(len(base))],axis=0).astype(np.float32)

TARGETS=None
def one(r):
 try:
  base,ta=feat_base(readwav(r['path']));Z=ctx6(base)
  return Z[base[:,13]<-0.6]
 except Exception:return np.zeros((0,195),dtype=np.float32)

def main():
 global TARGETS
 t=time.time();TARGETS=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
 rows=[json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-upstream-adapttrain-manifest.jsonl')]
 jobs=rows
 with Pool(6) as p:parts=p.map(one,jobs,chunksize=4)
 X=np.concatenate([x for x in parts if len(x)],axis=0)
 if len(X)>160000:X=X[np.linspace(0,len(X)-1,160000).astype(int)].copy()
 print('lowenergy frames',X.shape,'rows',len(jobs),'sec',time.time()-t,flush=True)
 for k in (16,32):
  km=MiniBatchKMeans(n_clusters=k,random_state=17,batch_size=4096,max_iter=160,n_init=1).fit(X)
  mu=km.cluster_centers_.astype(np.float32);var=np.zeros_like(mu);w=np.zeros(k,dtype=np.float32)
  for q in range(k):
   z=X[km.labels_==q]
   if len(z)<2:z=X
   var[q]=z.var(0)+0.03;w[q]=len(z)/len(X)
  out={'format':'tiny-explicit-lowenergy-filler-robust22-v1','components':k,'dims':X.shape[1],'means':mu,'variances':var,'log_weights':np.log(w).astype(np.float32),'train_frames':int(len(X)),'license':'CC-BY-4.0 FLEURS upstream train only','provenance':'robust q98-trim frames with normalized energy feature below -0.6; no teacher alignment needed'}
  fn=f'/tmp/fleurs-lowenergy-filler-robust22-kmeans{k}.pkl';pickle.dump(out,open(fn,'wb'));print('trained',k,fn,flush=True)
if __name__=='__main__':main()
