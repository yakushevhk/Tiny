# Validation-only context sweep for explicit quadratic DSP→pseudo-hidden bridge.
# Uses cached full DSP trajectories; every candidate remains finite multiply/add algebra.
import sys,pickle,numpy as np,time,os
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from build_rule_artifacts import dba
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from numba import njit,prange
tr,va=pickle.load(open('/tmp/msw100-hidden-center-cache.pkl','rb'))
@njit(cache=True)
def dtw(a,b):
 n=len(a);m=len(b);cost=np.full((n+1,m+1),1e100);cost[0,0]=0.0
 for i in range(1,n+1):
  for j in range(1,m+1):
   d=a[i-1]-b[j-1];c=np.dot(d,d)/len(d);best=cost[i-1,j]
   if cost[i,j-1]<best:best=cost[i,j-1]
   if cost[i-1,j-1]<best:best=cost[i-1,j-1]
   cost[i,j]=best+c
 return cost[n,m]/(n+m)
@njit(parallel=True,cache=True)
def evaldtw(X,Xl,T,Tl):
 out=np.empty((len(Xl),len(Tl)))
 for ii in prange(len(Xl)):
  for j in range(len(Tl)):out[ii,j]=dtw(X[ii,:Xl[ii]],T[j,:Tl[j]])
 return out
def pack(xs):
 lens=np.array([len(x) for x in xs]);m=max(lens);d=xs[0].shape[1];arr=np.zeros((len(xs),m,d))
 for i,x in enumerate(xs):arr[i,:len(x)]=x
 return arr,lens
def windows(z,past,future):
 base=z['base'];pad=np.pad(base,((past,future),(0,0)),mode='edge');out=[]
 for c in z['centers']:
  cc=max(0,min(len(base)-1,int(c)))+past
  out.append(pad[cc-past:cc+future+1].reshape(-1))
 return np.array(out)
def evaluate(past,future,pcadim=32):
 Xtr=np.concatenate([windows(z,past,future) for z in tr]);Htr=np.concatenate([z['H'] for z in tr])
 xs=StandardScaler().fit(Xtr);hs=StandardScaler().fit(Htr);hp=PCA(n_components=32,random_state=0).fit(hs.transform(Htr));xp=PCA(n_components=pcadim,random_state=0).fit(xs.transform(Xtr));poly=PolynomialFeatures(degree=2,include_bias=False)
 Q=poly.fit_transform(xp.transform(xs.transform(Xtr)));P=hp.transform(hs.transform(Htr));rg=Ridge(alpha=10).fit(Q,P)
 def pseq(z):return rg.predict(poly.transform(xp.transform(xs.transform(windows(z,past,future))))).astype(np.float32)
 def tseq(z):return hp.transform(hs.transform(z['H'])).astype(np.float32)
 Xv=np.concatenate([windows(z,past,future) for z in va]);Hv=np.concatenate([z['H'] for z in va]);pv=np.concatenate([pseq(z) for z in va]);tv=hp.transform(hs.transform(Hv));cos=np.mean(np.sum(pv*tv,1)/(np.linalg.norm(pv,axis=1)*np.linalg.norm(tv,axis=1)+1e-9))
 labs=sorted(set(z['label'] for z in tr));true=np.array([z['label'] for z in va]);labix=np.array([labs.index(x) for x in true])
 out={}
 for name,fun in [('pseudo',pseq),('oracle',tseq)]:
  seqs=[fun(z) for z in tr];vseq=[fun(z) for z in va];templates=[]
  for lab in labs:
   rr=[x for x,z in zip(seqs,tr) if z['label']==lab];templates.append(dba(rr,iters=3) if rr else np.zeros((3,32),dtype=np.float32))
  X,L=pack(vseq);T,TL=pack(templates);S=evaldtw(X,L,T,TL);out[name]=(np.mean(np.argmin(S,1)==labix),S)
 return cos,out,labs,true
t0=time.time()
for past,future,pcadim in [(10,10,32),(20,0,32),(30,0,32),(20,10,32),(30,10,32),(40,10,32),(20,10,16)]:
 cos,out,labs,true=evaluate(past,future,pcadim)
 print('ctx',past,future,'pca',pcadim,'cos',cos,'pseudo',out['pseudo'][0],'oracle',out['oracle'][0],'sec',time.time()-t0,flush=True)
 np.savez(f'/tmp/msw100-hiddenctx-p{past}-f{future}-pca{pcadim}.npz',S=out['pseudo'][1],labs=np.array(labs),true=true)
