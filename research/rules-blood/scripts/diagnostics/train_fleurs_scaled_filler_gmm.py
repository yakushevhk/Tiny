import sys,os,time,pickle
import numpy as np
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
from build_rule_artifacts import readwav
from multiprocessing import Pool
from sklearn.mixture import GaussianMixture
from scipy.io import wavfile

def load_tsv():
 rows=[]
 for line in open('/tmp/fleurs-hf/data/ru_ru/train.tsv',encoding='utf-8'):
  z=line.rstrip('\n').split('\t')
  if len(z)>=7:
   path='/tmp/fleurs-ru-train-audio/train/'+z[1]
   if os.path.exists(path): rows.append({'speaker':z[0],'path':path,'text':z[2],'norm':z[3]})
 return rows

def one(r):
 try:
  sr,raw=wavfile.read(r['path'])
  if sr!=16000:return ('bad-sr',None)
  if raw.dtype.kind=='i':pcm=raw.astype(np.float32)/32768.0
  else:pcm=raw.astype(np.float32)
  if pcm.ndim>1:pcm=pcm.mean(axis=1)
  base,trim_a,trim_b=B.uv_detail(pcm,'uv','cep-energy',trim_rel=0.02,trim_pad=6)
  pad=np.pad(base,((6,6),(0,0)),mode='edge')
  F=np.stack([np.concatenate([pad[i+j] for j in range(13)]) for i in range(len(base))],axis=0).astype(np.float32)
  # Deterministic thin sampling keeps memory bounded while preserving temporal diversity.
  return ('ok',F[::7].astype(np.float32))
 except Exception as e:
  return ('error '+str(e),None)

def main():
 rows=load_tsv();print('rows',len(rows),'speakers',len(set(x['speaker'] for x in rows)),flush=True)
 t=time.time()
 with Pool(8) as p:res=p.map(one,rows,chunksize=2)
 errs=[];Xs=[]
 for st,x in res:
  if st=='ok':Xs.append(x)
  else:errs.append(st)
 X=np.concatenate(Xs)
 if len(X)>160000:X=X[np.linspace(0,len(X)-1,160000).astype(int)].copy()
 print('scaled allspeech filler frames',X.shape,'errors',len(errs),errs[:5],'sec',time.time()-t,flush=True)
 for k in (16,32):
  t=time.time();g=GaussianMixture(k,covariance_type='diag',max_iter=150,reg_covar=1e-4,random_state=3,verbose=0)
  g.fit(X);print('trained scaled filler',k,'converged',g.converged_,'lower',round(g.lower_bound_,5),'sec',time.time()-t,flush=True)
  pickle.dump({'weights':g.weights_.astype(np.float32),'means':g.means_.astype(np.float32),'covariances':g.covariances_.astype(np.float32),'frames':len(X),'rows':len(rows),'source':'FLEURS ru_ru upstream train, all speech, deterministic stride 7'},open(f'/tmp/fleurs-scaled-allspeech-filler-gmm{k}.pkl','wb'))
if __name__=='__main__':main()
