# Aggregate exact blank-split triphone frames into explicit one-sided context backoff
# Gaussian inventories. Offline research artifact only; no neural inference.
import pickle,numpy as np,time,json,collections
from sklearn.cluster import KMeans
from multiprocessing import Pool

def train_one(args):
 name,parts=args;X=np.concatenate(parts).astype(np.float32,copy=False)
 if len(X)<50:return name,None,len(X)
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
 t=time.time();cf=pickle.load(open('/tmp/fleurs-upstream-blanksplit22-triphone-frames-ctx6-adapttrain.pkl','rb'))['classframes']
 groups=collections.defaultdict(list)
 for k,X in cf.items():
  bk,q=k.rsplit('#p',1);l,p,r=bk.split('|')
  groups[f'L|{l}|{p}#p{q}'].append(X)
  groups[f'R|{p}|{r}#p{q}'].append(X)
 names0=sorted(k for k,v in groups.items() if sum(len(x) for x in v)>=50)
 print('candidates',len(names0),flush=True)
 with Pool(8) as p:res=p.map(train_one,[(k,groups[k]) for k in names0],chunksize=2)
 good=[(n,o,c) for n,o,c in res if o is not None];names=[x[0] for x in good]
 K=len(names);M=16;D=next(iter(cf.values())).shape[1]
 mu=np.zeros((K,M,D),np.float32);var=np.ones((K,M,D),np.float32);weights=np.full((K,M),-30.0,dtype=np.float32)
 for j,(name,out,n) in enumerate(good):mu[j],var[j],weights[j]=out
 nph={}
 for name in names:
  bk,q=name.rsplit('#p',1);nph[bk]=max(nph.get(bk,0),int(q)+1)
 model={'format':'tiny-one-sided-context-gaussian-blanksplit22-v1','names':names,'mu':mu,'var':var,'weights':weights,'nphases':nph,'provenance':'one-sided context aggregation of blank-gap-split hidden/spectral-flux -22 upstream adapttrain frames; exact triphone classes pooled across the other context','license':'CC-BY-4.0 FLEURS/MFA offline research'}
 out='/tmp/triphone-gaussian-blanksplit22-one-sided16-adapttrain.pkl';pickle.dump(model,open(out,'wb'))
 print(json.dumps({'out':out,'classes':K,'sec':time.time()-t,'bytes':__import__('pathlib').Path(out).stat().st_size}),flush=True)
if __name__=='__main__':main()
