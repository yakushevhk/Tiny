# Train explicit context-marginalized phone/phase Gaussian mixtures from upstream continuous speech.
# These are a structural anti-model for unknown running speech, not a neural runtime dependency.
import pickle,numpy as np,time,re
from multiprocessing import Pool
from sklearn.cluster import KMeans

def parse_key(k):
 base,ph=k.rsplit('#p',1);parts=base.split('|')
 if len(parts)!=3:return None
 return parts[1],int(ph)
def train_one(args):
 key,X=args
 X=np.asarray(X,dtype=np.float32)
 if len(X)<24:return key,None,len(X)
 if len(X)>500:
  ix=np.linspace(0,len(X)-1,500).astype(int);X=X[ix]
 n=min(8,len(X)//4)
 if n<2:return key,None,len(X)
 km=KMeans(n_clusters=n,n_init=1,random_state=17).fit(X)
 q=len(km.cluster_centers_);mu=np.zeros((8,X.shape[1]),np.float32);var=np.zeros_like(mu);w=np.full(8,-30.0,dtype=np.float32)
 for c in range(q):
  z=X[km.labels_==c]
  if len(z)==0:continue
  mu[c]=z.mean(0);var[c]=z.var(0)+0.10;w[c]=np.log(len(z)/len(X)+1e-6)
 return key,(mu,var,w),len(X)

def main():
 t=time.time();cf=pickle.load(open('/tmp/fleurs-upstream-continuous-triphone-frames-ctx6-adapttrain.pkl','rb'))['classframes']
 groups={}
 for k,X in cf.items():
  pq=parse_key(k)
  if pq is None:continue
  p,q=pq;groups.setdefault((p,q),[]).append(X)
 jobs=[]
 for k,xs in groups.items():
  X=np.concatenate(xs,axis=0)
  if len(X)>=24:jobs.append((k,X))
 print('phone-phase groups',len(jobs),'frames',sum(len(x) for _,x in jobs),flush=True)
 with Pool(20) as pp:res=pp.map(train_one,jobs,chunksize=1)
 good={k:v for k,v,n in res if v is not None}
 phones=sorted({p for p,q in good});maxq=max(q for p,q in good)+1
 S=[]
 for p in phones:
  qs=sorted(q for pp,q in good if pp==p)
  S.append((p,qs))
 nstates=sum(len(qs) for p,qs in S);dims=next(iter(good.values()))[0].shape[1]
 mu=np.zeros((nstates,8,dims),np.float32);var=np.ones_like(mu);weights=np.full((nstates,8),-30.0,dtype=np.float32);names=[];nph={}
 ix=0
 for p,qs in S:
  nph[p]=len(qs)
  for q in qs:
   mm,vv,ww=good[(p,q)];mu[ix]=mm;var[ix]=vv;weights[ix]=ww;names.append(p+'#p'+str(q));ix+=1
 out={'format':'tiny-explicit-phone-backoff-filler-v1','names':names,'phones':phones,'nphases':nph,'mu':mu,'var':var,'weights':weights,'dims':dims,'mixtures':8,'license':'CC-BY-4.0 FLEURS upstream adaptation train; reserve speakers excluded; offline teacher segmentation','provenance':'context-marginalized teacher-aligned triphone frames'}
 pickle.dump(out,open('/tmp/fleurs-phone-backoff-filler-mix8-adapttrain.pkl','wb'))
 print('written states',nstates,'phones',len(phones),'sec',time.time()-t,'out /tmp/fleurs-phone-backoff-filler-mix8-adapttrain.pkl',flush=True)
if __name__=='__main__':main()
