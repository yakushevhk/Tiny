# Fast explicit filler approximation for scaled FLEURS train speech.
# Uses MiniBatchKMeans plus diagonal cluster moments rather than slow full EM; offline research artifact.
import sys,os,time,pickle
import numpy as np
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
from sklearn.cluster import MiniBatchKMeans
from scipy.io import wavfile
from multiprocessing import Pool
CACHE='/tmp/fleurs-scaled-filler-frames160k.pkl'
def load_tsv():
 rows=[]
 for line in open('/tmp/fleurs-hf/data/ru_ru/train.tsv',encoding='utf-8'):
  z=line.rstrip('\n').split('\t')
  if len(z)>=7:
   path='/tmp/fleurs-ru-train-audio/train/'+z[1]
   if os.path.exists(path):rows.append({'speaker':z[0],'path':path})
 return rows
def one(r):
 try:
  sr,raw=wavfile.read(r['path'])
  if sr!=16000:return None
  pcm=raw.astype(np.float32)/32768.0 if raw.dtype.kind=='i' else raw.astype(np.float32)
  if pcm.ndim>1:pcm=pcm.mean(axis=1)
  base,ta,tb=B.uv_detail(pcm,'uv','cep-energy',trim_rel=0.02,trim_pad=6)
  pad=np.pad(base,((6,6),(0,0)),mode='edge')
  F=np.stack([np.concatenate([pad[i+j] for j in range(13)]) for i in range(len(base))],axis=0).astype(np.float32)
  return F[::7]
 except Exception:return None
def getX():
 if os.path.exists(CACHE):return pickle.load(open(CACHE,'rb'))
 rows=load_tsv();print('rows',len(rows),flush=True);t=time.time()
 with Pool(6) as p:parts=p.map(one,rows,chunksize=3)
 X=np.concatenate([x for x in parts if x is not None],axis=0)
 if len(X)>160000:X=X[np.linspace(0,len(X)-1,160000).astype(int)].copy()
 print('frames',X.shape,'sec',time.time()-t,flush=True);pickle.dump(X,open(CACHE,'wb'));return X
def train(k,X):
 t=time.time();km=MiniBatchKMeans(n_clusters=k,random_state=5,batch_size=4096,max_iter=150,n_init=1).fit(X)
 mu=km.cluster_centers_.astype(np.float32);var=np.zeros_like(mu);w=np.zeros(k,dtype=np.float32)
 lab=km.labels_
 for q in range(k):
  z=X[lab==q]
  if len(z)<2:z=X
  var[q]=z.var(0)+0.03;w[q]=len(z)/len(X)
 out={'format':'tiny-explicit-scaled-filler-kmeans-v1','components':k,'dims':X.shape[1],'means':mu,'variances':var,'log_weights':np.log(w).astype(np.float32),'train_frames':int(len(X)),'license':'CC-BY-4.0 FLEURS upstream train only','provenance':'all speech frames, deterministic stride then uniform subsample; MiniBatchKMeans diagonal moments'}
 fn=f'/tmp/fleurs-scaled-allspeech-filler-gmm{k}.pkl';pickle.dump(out,open(fn,'wb'))
 print('trained kmeans filler',k,'sec',time.time()-t,'out',fn,flush=True)
X=getX()
for k in (16,32):train(k,X)
