# Scaling controls for correctly segmented symbolic posterior bridge:
# piece vs tri-context targets, input PCA dimension, and natural/balanced frame sampling.
import sys,json,pickle,numpy as np,time,gc
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_teacher_rules as B
from build_rule_artifacts import readwav
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from numba import njit,prange
cache=pickle.load(open('/tmp/msw100-flux-frame-cache.pkl','rb'));Xall=cache['X'];rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-pieces-compositional.json'))
def basefor(x):return B.uv_detail(readwav(x['path']),'uv','cep-energy')[0]
def addwin(base,f,past=10,future=10):
 pad=np.pad(base,((past,future),(0,0)),mode='edge');cc=max(0,min(len(base)-1,f))+past
 return pad[cc-past:cc+future+1].reshape(-1)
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
val=[x for x in rows if x['split']=='validation'];Wval=[]
for x in val:
 base=basefor(x);Wval.append(np.array([addwin(base,f) for f in range(len(base))],dtype=np.float32))
true=np.array([x['label'] for x in val])
# lexicon in both target spaces
def lexseq(names):
 mp={p:i for i,p in enumerate(names)};seqs=[];labs=[]
 for x in sorted(art['lexicon'],key=lambda z:z['label']):
  labs.append(x['label'])
  if names is cache['pieces']:seq=[mp.get(p.casefold(),0) for p in x['pieces']]
  else:seq=[mp.get(k,0) for k in x['unit_keys']]
  seqs.append(seq)
 starts=np.zeros(len(seqs),dtype=np.int64);flat=[]
 for j,s in enumerate(seqs):starts[j]=len(flat);flat.extend(s)
 return labs,seqs,np.array(flat,dtype=np.int64),np.array([len(x) for x in seqs],dtype=np.int64),starts
def run(target,pcadim,balance,cap,tag):
 names=cache['pieces'] if target=='piece' else cache['tris'];y=cache['yp'] if target=='piece' else cache['yt']
 if cap and len(Xall)>cap:
  if balance:
   sel=[]
   for c in range(len(names)):
    ix=np.flatnonzero(y==c)
    if len(ix)>cap//len(names):ix=ix[np.linspace(0,len(ix)-1,cap//len(names)).round().astype(int)]
    sel.append(ix)
   ix=np.sort(np.concatenate(sel))
  else:ix=np.linspace(0,len(Xall)-1,cap).round().astype(int)
 else:ix=np.arange(len(Xall))
 X=Xall[ix].astype(np.float32);yuse=y[ix];T=np.eye(len(names),dtype=np.float32)[yuse]
 xs=StandardScaler().fit(X);xp=PCA(n_components=pcadim,random_state=0).fit(xs.transform(X));poly=PolynomialFeatures(degree=2,include_bias=False);rg=Ridge(alpha=10).fit(poly.fit_transform(xp.transform(xs.transform(X))),T)
 Ptr=rg.predict(poly.transform(xp.transform(xs.transform(X))));mu=Ptr.mean(0);sd=Ptr.std(0)+1e-6
 del X,T,Ptr;gc.collect()
 Zs=[]
 for W in Wval:
  S=rg.predict(poly.transform(xp.transform(xs.transform(W))));Zs.append(((S-mu)/sd).astype(np.float32))
 labs,seqs,seqids,slens,starts=lexseq(names);labix=np.array([labs.index(x) for x in true]);E,El=pack([-z for z in Zs]);S=evalseq(E,El,seqids,slens,starts);acc=np.mean(np.argmin(S,1)==labix);top5=np.mean([labix[i] in np.argsort(S[i])[:5] for i in range(len(S))])
 print(tag,'target',target,'pca',pcadim,'balance',balance,'rowsamples',len(ix),'validation',acc,'top5',top5,'sec',time.time()-t0,flush=True)
 np.savez('/tmp/msw100-symbolic-'+tag+'-validation.npz',S=S,labs=np.array(labs),true=true)
 pickle.dump({'scaler':xs,'input_pca':xp,'poly':poly,'ridge':rg,'mean':mu,'std':sd,'names':names,'target':target,'pcadim':pcadim,'balance':balance},open('/tmp/msw100-symbolic-'+tag+'-model.pkl','wb'))
t0=time.time()
for args in [('piece',32,False,180000,'piece32'),('piece',64,False,180000,'piece64'),('tri',32,False,180000,'tri32'),('tri',64,False,180000,'tri64'),('tri',32,True,180000,'tri32bal')]:
 try:run(*args)
 except Exception as e:print('FAILED',args,repr(e),flush=True)
