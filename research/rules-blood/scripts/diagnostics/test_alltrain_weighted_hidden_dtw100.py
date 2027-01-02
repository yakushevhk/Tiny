# Fisher-weighted explicit DTW in pseudo/true hidden PCA space.
# Tests whether discriminative dimension weighting, rather than raw hidden-vector reconstruction,
# is the missing runtime-shaped bridge component.
import sys,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from build_rule_artifacts import dba
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from numba import njit,prange
tr,va=pickle.load(open('/tmp/msw100-alltrain-hidden-center-cache.pkl','rb'))
@njit(cache=True)
def dtw(a,b,w):
 n=len(a);m=len(b);cost=np.full((n+1,m+1),1e100);cost[0,0]=0.0
 for i in range(1,n+1):
  for j in range(1,m+1):
   d=a[i-1]-b[j-1];c=np.sum(w*d*d)/(np.sum(w)+1e-9);best=cost[i-1,j]
   if cost[i,j-1]<best:best=cost[i,j-1]
   if cost[i-1,j-1]<best:best=cost[i-1,j-1]
   cost[i,j]=best+c
 return cost[n,m]/(n+m)
@njit(parallel=True,cache=True)
def evaldtw(X,Xl,T,Tl,w):
 out=np.empty((len(Xl),len(Tl)))
 for ii in prange(len(Xl)):
  for j in range(len(Tl)):out[ii,j]=dtw(X[ii,:Xl[ii]],T[j,:Tl[j]],w)
 return out
def pack(xs):
 lens=np.array([len(x) for x in xs]);m=max(lens);d=xs[0].shape[1];arr=np.zeros((len(xs),m,d))
 for i,x in enumerate(xs):arr[i,:len(x)]=x
 return arr,lens
def windows(z,past=10,future=10):
 base=z['base'];pad=np.pad(base,((past,future),(0,0)),mode='edge');out=[]
 for c in z['centers']:
  cc=max(0,min(len(base)-1,int(c)))+past;out.append(pad[cc-past:cc+future+1].reshape(-1))
 return np.array(out)
def fisher_weights(seqs,zs,labs):
 stats=np.array([x.mean(0) for x in seqs]);y=np.array([z['label'] for z in zs]);w=np.zeros(stats.shape[1])
 for d in range(stats.shape[1]):
  means=[];within=[]
  for lab in labs:
   v=stats[y==lab,d]
   if len(v):means.append(v.mean());within.append(v.var())
  w[d]=np.var(means)/(np.mean(within)+1e-6)
 return w/(w.mean()+1e-9)
t0=time.time();Xtr=np.concatenate([windows(z) for z in tr]);Htr=np.concatenate([z['H'] for z in tr]);xs=StandardScaler().fit(Xtr);hs=StandardScaler().fit(Htr);hp=PCA(n_components=32,random_state=0).fit(hs.transform(Htr));xp=PCA(n_components=32,random_state=0).fit(xs.transform(Xtr));poly=PolynomialFeatures(degree=2,include_bias=False);rg=Ridge(alpha=10).fit(poly.fit_transform(xp.transform(xs.transform(Xtr))),hp.transform(hs.transform(Htr)))
def pseq(z):return rg.predict(poly.transform(xp.transform(xs.transform(windows(z))))).astype(np.float32)
def tseq(z):return hp.transform(hs.transform(z['H'])).astype(np.float32)
labs=sorted(set(z['label'] for z in tr));true=np.array([z['label'] for z in va]);labix=np.array([labs.index(x) for x in true])
print('fit sec',time.time()-t0,flush=True)
for name,fun in [('pseudo',pseq),('oracle',tseq)]:
 seqs=[fun(z) for z in tr];vseq=[fun(z) for z in va];templates=[]
 for lab in labs:
  rr=[x for x,z in zip(seqs,tr) if z['label']==lab];templates.append(dba(rr,iters=3) if rr else np.zeros((3,32),dtype=np.float32))
 fw=fisher_weights(seqs,tr,labs);X,L=pack(vseq);T,TL=pack(templates)
 for wname,w in [('uniform',np.ones(32)),('fisher',fw),('fisher-sqrt',np.sqrt(fw))]:
  S=evaldtw(X,L,T,TL,w);acc=np.mean(np.argmin(S,1)==labix);top5=np.mean([labix[i] in np.argsort(S[i])[:5] for i in range(len(S))]);print(name,wname,'validation',acc,'top5',top5,'wmax/mean',w.max()/w.mean(),'sec',time.time()-t0,flush=True)
  if wname=='fisher':np.savez('/tmp/msw100-alltrain-'+name+'-fisher-hidden-validation.npz',S=S,labs=np.array(labs),true=true)
 print(name,'fisher weights',np.round(fw,3),flush=True)
