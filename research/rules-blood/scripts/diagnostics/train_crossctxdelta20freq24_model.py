# Train continuous-only expanded triphone Gaussian inventory. Offline research artifact.
import pickle,numpy as np,time,json
from sklearn.cluster import KMeans
from multiprocessing import Pool

def train_one(args):
 name,X=args;X=np.asarray(X,dtype=np.float32)
 if len(X)<24:return name,None,len(X)
 if len(X)>500:X=X[np.linspace(0,len(X)-1,500).astype(int)]
 n=min(16,len(X)//4)
 km=KMeans(n_clusters=n,n_init=1,random_state=17).fit(X)
 D=X.shape[1];mu=np.zeros((16,D),np.float32);var=np.ones((16,D),np.float32);w=np.full(16,-30.0,dtype=np.float32)
 for q in range(len(km.cluster_centers_)):
  z=X[km.labels_==q]
  if len(z)<2:z=X
  mu[q]=z.mean(0);var[q]=z.var(0)+0.03;w[q]=np.log(len(z)/len(X)+1e-6)
 return name,(mu,var,w),len(X)

def main():
 t=time.time();cf=pickle.load(open('/tmp/fleurs-upstream-crossctxdelta20-triphone-frames-ctx6-adapttrain.pkl','rb'))['classframes']
 names0=sorted(k for k in cf if len(cf[k])>=24)
 print('candidates',len(names0),flush=True)
 with Pool(16) as p:res=p.map(train_one,[(k,cf[k]) for k in names0],chunksize=4)
 good=[(n,o,c) for n,o,c in res if o is not None];names=[x[0] for x in good]
 K=len(names);M=16;D=next(iter(cf.values())).shape[1]
 mu=np.zeros((K,M,D),np.float32);var=np.ones((K,M,D),np.float32);weights=np.full((K,M),-30.0,dtype=np.float32)
 for j,(name,out,n) in enumerate(good):mu[j],var[j],weights[j]=out
 nph={}
 for name in names:
  bk,q=name.rsplit('#p',1);nph[bk]=max(nph.get(bk,0),int(q)+1)
 model={'format':'tiny-expanded-triphone-gaussian-continuous-only-v1','names':names,'mu':mu,'var':var,'weights':weights,'nphases':nph,'provenance':'cross-word-context hidden/spectral-flux -22 segmented upstream adapttrain unrestricted triphones, reserve speakers excluded, variance floor .03','license':'CC-BY-4.0 FLEURS/MFA offline research'}
 out='/tmp/triphone-gaussian-crossctxdelta20freq24-16-adapttrain.pkl';pickle.dump(model,open(out,'wb'))
 print(json.dumps({'out':out,'classes':K,'sec':time.time()-t,'bytes':__import__('pathlib').Path(out).stat().st_size}),flush=True)
if __name__=='__main__':main()
