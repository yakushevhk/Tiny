# Train expanded continuous triphone inventory while preserving the validated isolated+continuous
# hybrid distributions for the original closed-lexicon classes. Offline research artifact.
import pickle,numpy as np,time,json
from sklearn.cluster import KMeans
from multiprocessing import Pool

def train_one(args):
 name,X=args
 X=np.asarray(X,dtype=np.float32)
 if len(X)<24:return name,None,len(X)
 if len(X)>500:
  ix=np.linspace(0,len(X)-1,500).astype(int);X=X[ix]
 n=min(16,len(X)//4)
 if n<2:return name,None,len(X)
 km=KMeans(n_clusters=n,n_init=1,random_state=17).fit(X)
 D=X.shape[1];mu=np.zeros((16,D),np.float32);var=np.ones((16,D),np.float32);w=np.full(16,-30.0,dtype=np.float32)
 for q in range(len(km.cluster_centers_)):
  z=X[km.labels_==q]
  if len(z)<2:z=X
  mu[q]=z.mean(0);var[q]=z.var(0)+0.03;w[q]=np.log(len(z)/len(X)+1e-6)
 return name,(mu,var,w),len(X)

def main():
 t=time.time();base=pickle.load(open('/tmp/msw100-triphone-gaussian-hybrid16-upstream-vf003-adapttrain-ctx6.pkl','rb'))
 cf=pickle.load(open('/tmp/fleurs-upstream-expanded-triphone-frames-ctx6-adapttrain.pkl','rb'))['classframes']
 old=set(base['names']);newnames=sorted(k for k in cf if k not in old and len(cf[k])>=50)
 print('base classes',len(old),'expanded new candidates >=50 frames',len(newnames),flush=True)
 with Pool(16) as p:res=p.map(train_one,[(k,cf[k]) for k in newnames],chunksize=4)
 good=[];skipped=[]
 for name,out,n in res:
  if out is None:skipped.append((name,n))
  else:good.append((name,out,n))
 names=list(base['names'])+[x[0] for x in good]
 K=len(names);M=16;D=base['mu'].shape[2]
 mu=np.zeros((K,M,D),np.float32);var=np.ones((K,M,D),np.float32);weights=np.full((K,M),-30.0,dtype=np.float32)
 mu[:len(base['names'])]=base['mu'];var[:len(base['names'])]=base['var'];weights[:len(base['names'])]=base['weights']
 for j,(name,out,n) in enumerate(good,start=len(base['names'])):mu[j],var[j],weights[j]=out
 nph=dict(base['nphases'])
 for name in names:
  bk,q=name.rsplit('#p',1);nph[bk]=max(nph.get(bk,0),int(q)+1)
 model={'format':'tiny-expanded-triphone-gaussian-v1','names':names,'mu':mu.astype(np.float32),'var':var.astype(np.float32),'weights':weights.astype(np.float32),'nphases':nph,'trained_new':[(x[0],x[2]) for x in good],'skipped_new':skipped,'provenance':'original hybrid16 adapttrain classes plus unrestricted continuous triphone classes; reserve speakers excluded; variance floor 0.03; max 500 frames/class','license':'CC-BY-4.0 FLEURS/MFA offline research'}
 out='/tmp/msw100-triphone-gaussian-expanded16-adapttrain-ctx6.pkl';pickle.dump(model,open(out,'wb'))
 print(json.dumps({'out':out,'classes':len(names),'new_trained':len(good),'skipped':len(skipped),'sec':time.time()-t,'bytes':__import__('pathlib').Path(out).stat().st_size}),flush=True)
if __name__=='__main__':main()
