# Context-window sweep for tri-context symbolic posterior bridge using cached DSP trajectories.
import sys,json,pickle,numpy as np,time,gc
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.decomposition import PCA
from numba import njit,prange
basecache=pickle.load(open('/tmp/msw100-flux-base-cache.pkl','rb'));framecache=pickle.load(open('/tmp/msw100-flux-frame-cache.pkl','rb'));art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-pieces-compositional.json'));names=framecache['tris'];mp={p:i for i,p in enumerate(names)}
def center(key):
 p=key.split('|');return p[1] if len(p)==3 else key
@njit(cache=True)
def gdtw(cost):
 n,m=cost.shape;dp=np.full((n+1,m+1),1e100);dp[0,0]=0.0
 for i in range(1,n+1):
  for j in range(1,m+1):
   best=dp[i-1,j]
   if dp[i,j-1]<best:best=dp[i,j-1]
   if dp[i-1,j-1]<best:best=dp[i-1,j-1]
   dp[i,j]=best+cost[i-1,j-1]
 return dp[n,m]/(n+m)
@njit(parallel=True,cache=True)
def evalseq(E,El,seqids,slens,starts):
 out=np.empty((len(El),len(slens)))
 for ii in prange(len(El)):
  n=El[ii]
  for j in range(len(slens)):
   m=slens[j];cost=np.empty((n,m))
   for a in range(n):
    for b in range(m):cost[a,b]=E[ii,a,seqids[starts[j]+b]]
   out[ii,j]=gdtw(cost)
 return out
def pack(xs):
 lens=np.array([len(x) for x in xs]);m=max(lens);d=xs[0].shape[1];arr=np.zeros((len(xs),m,d),dtype=np.float32)
 for i,x in enumerate(xs):arr[i,:len(x)]=x
 return arr,lens
# lexicon
labs=[];seqs=[]
for x in sorted(art['lexicon'],key=lambda z:z['label']):labs.append(x['label']);seqs.append([mp.get(k,0) for k in x['unit_keys']])
starts=np.zeros(len(seqs),dtype=np.int64);flat=[]
for j,s in enumerate(seqs):starts[j]=len(flat);flat.extend(s)
seqids=np.array(flat,dtype=np.int64);slens=np.array([len(x) for x in seqs],dtype=np.int64)
train=[];val=[]
for rid,z0 in basecache.items():
 z=dict(z0);z['id']=rid
 (train if z['split']=='train' else val).append(z) if z['split'] in ('train','validation') else None
true=np.array([z['label'] for z in val]);labix=np.array([labs.index(x) for x in true])
def windows(base,f,past,future):
 b=base.astype(np.float32);pad=np.pad(b,((past,future),(0,0)),mode='edge');cc=max(0,min(len(b)-1,f))+past
 return pad[cc-past:cc+future+1].reshape(-1)
def run(past,future,pcadim=64,cap=180000):
 # construct capped sample directly, preserving row order and class distribution approximately
 X=[];Y=[]
 for z in train:
  for key,fa,fb in z['segments']:
   for f in range(fa,fb):X.append((z['id'],key,f))
 # deterministic uniform sample over flattened frame list
 if len(X)>cap:sel=set(np.linspace(0,len(X)-1,cap).round().astype(int).tolist())
 else:sel=set(range(len(X)))
 byrow={}
 for i,(rid,key,f) in enumerate(X):
  if i in sel:byrow.setdefault(rid,[]).append((key,f))
 Xs=[];ys=[]
 for z in train:
  if z['id'] not in byrow:continue
  b=z['base'].astype(np.float32)
  for key,f in byrow[z['id']]:Xs.append(windows(b,f,past,future));ys.append(mp[key])
 X=np.array(Xs,dtype=np.float32);y=np.array(ys,dtype=np.int64);del Xs;gc.collect()
 xs=StandardScaler().fit(X);xp=PCA(n_components=pcadim,random_state=0).fit(xs.transform(X));poly=PolynomialFeatures(degree=2,include_bias=False);qdim=len(poly.fit_transform(xp.transform(xs.transform(X[:2])))[0])+1;A=np.zeros((qdim,qdim));Bm=np.zeros((qdim,len(names)))
 for st in range(0,len(X),20000):
  Q=np.concatenate([poly.transform(xp.transform(xs.transform(X[st:st+20000]))).astype(np.float64),np.ones((min(20000,len(X)-st),1))],axis=1);T=np.eye(len(names),dtype=np.float32)[y[st:st+20000]].astype(np.float64);A+=Q.T@Q;Bm+=Q.T@T
 A.flat[::qdim+1]+=10;coef=np.linalg.solve(A,Bm);nn=min(50000,len(X));Q=np.concatenate([poly.transform(xp.transform(xs.transform(X[:nn]))).astype(np.float64),np.ones((nn,1))],axis=1);P=Q@coef;mu=P.mean(0);sd=P.std(0)+1e-6
 def predbase(base):
  b=base.astype(np.float32);W=np.array([windows(b,f,past,future) for f in range(len(b))],dtype=np.float32);return (np.concatenate([poly.transform(xp.transform(xs.transform(W))),np.ones((len(W),1))],axis=1)@coef-mu)/sd
 E,El=pack([-predbase(z['base']).astype(np.float32) for z in val]);S=evalseq(E,El,seqids,slens,starts);acc=np.mean(np.argmin(S,1)==labix);top5=np.mean([labix[i] in np.argsort(S[i])[:5] for i in range(len(S))]);tag=f'p{past}f{future}'
 print(tag,'samples',len(X),'validation',acc,'top5',top5,'sec',time.time()-t0,flush=True);np.savez('/tmp/msw100-symbolic-ctx'+tag+'-validation.npz',S=S,labs=np.array(labs),true=true)
 del X,A,Bm,coef;gc.collect()
t0=time.time()
for past,future in [(5,5),(5,10),(10,5),(15,10),(10,15),(20,5)]:
 try:run(past,future)
 except Exception as e:print('FAILED',past,future,repr(e),flush=True)
