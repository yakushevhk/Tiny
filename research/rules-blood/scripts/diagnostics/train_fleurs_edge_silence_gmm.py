# Explicit edge/non-speech Gaussian components for keyword-filler competition.
# These are not a neural VAD: just transparent diagonal Gaussian clusters of low-energy edge frames.
import sys,json,pickle,time
import numpy as np
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
from build_rule_artifacts import readwav
from multiprocessing import Pool
from sklearn.cluster import MiniBatchKMeans

def ctx6(base):
 pad=np.pad(base,((6,6),(0,0)),mode='edge')
 return np.stack([np.concatenate([pad[i+j] for j in range(13)]) for i in range(len(base))],axis=0).astype(np.float32)
def one(r):
 try:
  pcm=readwav(r['path']);base,ta,tb=B.uv_detail(pcm,'uv','cep-energy',trim_rel=0.02,trim_pad=6);Z=ctx6(base)
  n=min(10,len(Z)//3)
  if n<=0:return None
  return np.concatenate([Z[:n],Z[-n:]],axis=0)
 except Exception:return None
def main():
 rows=[json.loads(x) for x in open('/tmp/fleurs-ru-upstream-train-pure-pcm16-manifest.jsonl')];t=time.time()
 with Pool(8) as p:parts=p.map(one,rows,chunksize=8)
 X=np.concatenate([x for x in parts if x is not None],axis=0)
 print('edge frames',X.shape,'rows',len(rows),'sec',time.time()-t,flush=True)
 for k in (4,8):
  km=MiniBatchKMeans(n_clusters=k,random_state=7,batch_size=2048,max_iter=100,n_init=1).fit(X)
  mu=km.cluster_centers_.astype(np.float32);var=np.zeros_like(mu);w=np.zeros(k,dtype=np.float32)
  for q in range(k):
   z=X[km.labels_==q]
   if len(z)<2:z=X
   var[q]=z.var(0)+0.03;w[q]=len(z)/len(X)
  out={'format':'tiny-explicit-edge-filler-kmeans-v1','components':k,'dims':X.shape[1],'means':mu,'variances':var,'log_weights':np.log(w).astype(np.float32),'train_frames':int(len(X)),'license':'CC-BY-4.0 FLEURS upstream train only','provenance':'first/last ten correct-trim UV frames per upstream train row; includes endpoint low-energy and edge-padding context'}
  fn=f'/tmp/fleurs-edge-filler-kmeans{k}.pkl';pickle.dump(out,open(fn,'wb'));print('trained edge filler',k,'out',fn,flush=True)
if __name__=='__main__':main()
