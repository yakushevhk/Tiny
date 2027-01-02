# Parallel variance-floored upstream continuous Gaussian adaptation.
import pickle,numpy as np,time,json,os
from sklearn.cluster import KMeans
from multiprocessing import Pool
base=pickle.load(open('/tmp/msw100-triphone-gaussian-correcttrim-ctx6-mix8.pkl','rb'))
cf=pickle.load(open('/tmp/fleurs-upstream-continuous-triphone-frames-ctx6-adapttrain.pkl','rb'))['classframes']
names=base['names'];iso_mu=base['mu'];iso_var=base['var'];iso_w=base['weights'];K,mix,D=iso_mu.shape
def train_one(args):
 ki,name=args;X=cf.get(name)
 if X is None or len(X)<24:return ki,None,0
 X=np.asarray(X,dtype=np.float32)
 if len(X)>500:
  ix=np.linspace(0,len(X)-1,500).astype(int);X=X[ix]
 km=KMeans(n_clusters=8,n_init=1,random_state=17).fit(X)
 mu=np.empty((8,D),dtype=np.float32);var=np.empty((8,D),dtype=np.float32);w=np.empty(8,dtype=np.float32)
 for q in range(8):
  z=X[km.labels_==q]
  if len(z)<2:z=X
  mu[q]=z.mean(0);var[q]=z.var(0)+0.03;w[q]=np.log(len(z)/len(X)+1e-6)
 return ki,(mu,var,w),len(X)
def main():
 t=time.time();res=[]
 with Pool(8) as p:res=p.map(train_one,enumerate(names),chunksize=8)
 cont_mu=iso_mu.copy();cont_var=iso_var.copy();cont_w=iso_w.copy();trained=[];fallback=[]
 for ki,out,n in res:
  if out is None:fallback.append((names[ki],n));continue
  mu,var,w=out;cont_mu[ki]=mu;cont_var[ki]=var;cont_w[ki]=w;trained.append((names[ki],n))
 hy_mu=np.concatenate([iso_mu,cont_mu],axis=1).astype(np.float32);hy_var=np.concatenate([iso_var,cont_var],axis=1).astype(np.float32);hy_w=np.concatenate([iso_w-np.log(2.0),cont_w-np.log(2.0)],axis=1).astype(np.float32)
 model={'names':names,'mu':hy_mu,'var':hy_var,'weights':hy_w,'nphases':base['nphases'],'continuous_trained':trained,'fallback':fallback,'provenance':'hybrid16 upstream FLEURS adaptation-train continuous adaptation (reserve speakers excluded), variance floor 0.03, max 500 frames/class, offline research only'}
 out='/tmp/msw100-triphone-gaussian-hybrid16-upstream-vf003-adapttrain-ctx6.pkl';pickle.dump(model,open(out,'wb'))
 print(json.dumps({'out':out,'trained':len(trained),'fallback':len(fallback),'frames':sum(x[1] for x in trained),'sec':time.time()-t}),flush=True)
if __name__=='__main__':main()
