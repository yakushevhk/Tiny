# Context-marginalized phone/phase mixtures from round2 acoustically aligned frames.
import pickle,numpy as np,time
from multiprocessing import Pool
from sklearn.cluster import KMeans

def parse_key(k):
 base,ph=k.rsplit('#p',1);parts=base.split('|')
 return (parts[1],int(ph)) if len(parts)==3 else None
def train_one(args):
 key,X=args;X=np.asarray(X,dtype=np.float32)
 if len(X)<24:return key,None,len(X)
 if len(X)>500:X=X[np.linspace(0,len(X)-1,500).astype(int)]
 n=min(16,len(X)//4)
 if n<2:return key,None,len(X)
 km=KMeans(n_clusters=n,n_init=1,random_state=17).fit(X);D=X.shape[1]
 mu=np.zeros((16,D),np.float32);var=np.ones_like(mu);w=np.full(16,-30.0,dtype=np.float32)
 for c in range(len(km.cluster_centers_)):
  z=X[km.labels_==c]
  if len(z)<2:z=X
  mu[c]=z.mean(0);var[c]=z.var(0)+0.03;w[c]=np.log(len(z)/len(X)+1e-6)
 return key,(mu,var,w),len(X)
def main():
 t=time.time();cf=pickle.load(open('/tmp/fleurs-upstream-crossctxdelta20-triphone-frames-ctx6-adapttrain.pkl','rb'))['classframes'];groups={}
 for k,X in cf.items():
  pq=parse_key(k)
  if pq:groups.setdefault(pq,[]).append(X)
 jobs=[]
 for k,xs in groups.items():
  X=np.concatenate(xs,axis=0)
  if len(X)>=24:jobs.append((k,X))
 print('groups',len(jobs),'frames',sum(len(x) for _,x in jobs),flush=True)
 with Pool(16) as pp:res=pp.map(train_one,jobs,chunksize=1)
 good={k:v for k,v,n in res if v is not None};phones=sorted({p for p,q in good});names=[];mu=[];var=[];weights=[];nph={}
 for p in phones:
  qs=sorted(q for pp,q in good if pp==p);nph[p]=len(qs)
  for q in qs:
   mm,vv,ww=good[(p,q)];names.append(p+'#p'+str(q));mu.append(mm);var.append(vv);weights.append(ww)
 out={'format':'tiny-explicit-phone-backoff-crossctxdelta20-v1','names':names,'phones':phones,'nphases':nph,'mu':np.array(mu,np.float32),'var':np.array(var,np.float32),'weights':np.array(weights,np.float32),'dims':mu[0].shape[1],'mixtures':16,'license':'CC-BY-4.0 FLEURS upstream adapttrain; reserve excluded','provenance':'context-marginalized cross-word-context delta20 triphone frames'}
 pickle.dump(out,open('/tmp/fleurs-phone-backoff-crossctxdelta20-mix16.pkl','wb'))
 print('written',len(names),'states',len(phones),'phones sec',time.time()-t,flush=True)
if __name__=='__main__':main()
