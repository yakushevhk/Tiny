# Transparent low-energy/non-speech filler components selected by the explicit normalized energy feature.
import sys,json,pickle,time
import numpy as np
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
from build_rule_artifacts import readwav
from multiprocessing import Pool
from sklearn.cluster import MiniBatchKMeans

def ctx6(base):
 pad=np.pad(base,((6,6),(0,0)),mode='edge')
 return np.stack([np.concatenate([pad[i+6] if j==6 else pad[i+j]-pad[i+6] for j in range(13)]) for i in range(len(base))],axis=0).astype(np.float32)
def one(r):
 try:
  pcm=readwav(r['path']);base,ta,tb=B.uv_detail(pcm,'uv','cep-energy',trim_rel=0.02,trim_pad=6);Z=ctx6(base)
  # base[:,13] is 0.5*z-scored frame energy. -0.6 is a conservative low-energy/pause region.
  return Z[base[:,13]<-0.6]
 except Exception:return np.zeros((0,195),dtype=np.float32)
def main():
 rows=[json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-upstream-adapttrain-manifest.jsonl')];t=time.time()
 with Pool(6) as p:parts=p.map(one,rows,chunksize=8)
 X=np.concatenate([x for x in parts if len(x)],axis=0)
 if len(X)>120000:X=X[np.linspace(0,len(X)-1,120000).astype(int)].copy()
 print('lowenergy frames',X.shape,'rows',len(rows),'sec',time.time()-t,flush=True)
 for k in (8,16):
  km=MiniBatchKMeans(n_clusters=k,random_state=11,batch_size=4096,max_iter=120,n_init=1).fit(X)
  mu=km.cluster_centers_.astype(np.float32);var=np.zeros_like(mu);w=np.zeros(k,dtype=np.float32)
  for q in range(k):
   z=X[km.labels_==q]
   if len(z)<2:z=X
   var[q]=z.var(0)+0.03;w[q]=len(z)/len(X)
  out={'format':'tiny-explicit-lowenergy-filler-kmeans-v1','components':k,'dims':X.shape[1],'means':mu,'variances':var,'log_weights':np.log(w).astype(np.float32),'train_frames':int(len(X)),'license':'CC-BY-4.0 FLEURS upstream train only','provenance':'frames with normalized energy feature below -0.6 in correct-trim UV continuous adaptation-train rows, center+delta context; rejection reserve speakers excluded'}
  fn=f'/tmp/fleurs-lowenergy-filler-delta-kmeans{k}-adapttrain.pkl';pickle.dump(out,open(fn,'wb'));print('trained lowenergy filler',k,'out',fn,flush=True)
if __name__=='__main__':main()
