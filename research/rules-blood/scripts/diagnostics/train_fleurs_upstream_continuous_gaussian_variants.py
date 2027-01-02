# Variance-floored and backoff-smoothed continuous Gaussian adaptations.
import pickle,numpy as np,time,json
from sklearn.cluster import KMeans
base=pickle.load(open('/tmp/msw100-triphone-gaussian-correcttrim-ctx6-mix8.pkl','rb'))
cf=pickle.load(open('/tmp/fleurs-upstream-continuous-triphone-frames-ctx6.pkl','rb'))['classframes']
names=base['names'];iso_mu=base['mu'];iso_var=base['var'];iso_w=base['weights'];K,mix,D=iso_mu.shape
def centerphase(name):
 b,q=name.rsplit('#p',1);parts=b.split('|');return parts[1]+'#p'+q
agg={}
for k,X in cf.items():agg.setdefault(centerphase(k),[]).append(X)
agg={k:np.concatenate(v,axis=0) for k,v in agg.items()}
print('backoff centers',len(agg),'frames',sum(len(x) for x in agg.values()),flush=True)
def train_one(backoff=False,floor=0.10,out='/tmp/x.pkl',tag='x'):
 cont_mu=iso_mu.copy();cont_var=iso_var.copy();cont_w=iso_w.copy();trained=[];fallback=[];t=time.time()
 for ki,name in enumerate(names):
  X=cf.get(name)
  if X is not None and backoff and len(X)<100:
   z=agg.get(centerphase(name))
   if z is not None and len(z)>len(X):
    if len(z)>120:
     ix=np.linspace(0,len(z)-1,120).astype(int);z=z[ix]
    X=np.concatenate([X,z],axis=0)
  if X is not None and len(X)>=24:
   X=np.asarray(X,dtype=np.float32)
   if len(X)>500:
    ix=np.linspace(0,len(X)-1,500).astype(int);X=X[ix]
   km=KMeans(n_clusters=8,n_init=1,random_state=17).fit(X)
   for q in range(8):
    z=X[km.labels_==q]
    if len(z)<2:z=X
    cont_mu[ki,q]=z.mean(0);cont_var[ki,q]=z.var(0)+floor;cont_w[ki,q]=np.log(len(z)/len(X)+1e-6)
   trained.append((name,len(X)))
  else:fallback.append((name,0 if X is None else len(X)))
 hy_mu=np.concatenate([iso_mu,cont_mu],axis=1).astype(np.float32);hy_var=np.concatenate([iso_var,cont_var],axis=1).astype(np.float32);hy_w=np.concatenate([iso_w-np.log(2.0),cont_w-np.log(2.0)],axis=1).astype(np.float32)
 model={'names':names,'mu':hy_mu,'var':hy_var,'weights':hy_w,'nphases':base['nphases'],'continuous_trained':trained,'fallback':fallback,'provenance':'hybrid16 upstream continuous adaptation variant '+tag}
 pickle.dump(model,open(out,'wb'))
 print(json.dumps({'tag':tag,'out':out,'trained':len(trained),'frames':sum(x[1] for x in trained),'sec':time.time()-t}),flush=True)
train_one(False,0.10,'/tmp/msw100-triphone-gaussian-hybrid16-upstream-vf010-ctx6.pkl','vf010')
train_one(True,0.10,'/tmp/msw100-triphone-gaussian-hybrid16-upstream-backoff-vf010-ctx6.pkl','backoff-vf010')
