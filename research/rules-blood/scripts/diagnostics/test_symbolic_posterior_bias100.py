# High-dimensional/full-frame symbolic posterior controls using explicit covariance ridge regression.
# The fitted map remains finite polynomial algebra; this script is offline extraction research.
import sys,json,pickle,numpy as np,time,gc
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_teacher_rules as B
from build_rule_artifacts import readwav
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.decomposition import PCA
from numba import njit,prange
cache=pickle.load(open('/tmp/msw100-flux-frame-cache.pkl','rb'));Xall=cache['X'];y=cache['yt'];names=cache['tris'];rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-pieces-compositional.json'))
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
true=np.array([x['label'] for x in val]);mp={p:i for i,p in enumerate(names)};labs=[];seqs=[]
for x in sorted(art['lexicon'],key=lambda z:z['label']):labs.append(x['label']);seqs.append([mp.get(k,0) for k in x['unit_keys']])
starts=np.zeros(len(seqs),dtype=np.int64);flat=[]
for j,s in enumerate(seqs):starts[j]=len(flat);flat.extend(s)
seqids=np.array(flat,dtype=np.int64);slens=np.array([len(x) for x in seqs],dtype=np.int64);labix=np.array([labs.index(x) for x in true])
def run(pcadim,cap,tag):
 if cap and len(Xall)>cap:ix=np.linspace(0,len(Xall)-1,cap).round().astype(int)
 else:ix=np.arange(len(Xall))
 # fit scaler/PCA on deterministic cap for tractability, then covariance-train on the same subset
 Xfit=Xall[ix].astype(np.float32);xs=StandardScaler().fit(Xfit);xp=PCA(n_components=pcadim,random_state=0).fit(xs.transform(Xfit));poly=PolynomialFeatures(degree=2,include_bias=False)
 qdim=len(poly.fit_transform(xp.transform(xs.transform(Xfit[:2])))[0])+1;nc=len(names);A=np.zeros((qdim,qdim),dtype=np.float64);Bm=np.zeros((qdim,nc),dtype=np.float64)
 # covariance in batches; no giant materialized quadratic matrix
 for st in range(0,len(ix),20000):
  X=Xall[ix[st:st+20000]].astype(np.float32);Z=xp.transform(xs.transform(X));Q=np.concatenate([poly.transform(Z).astype(np.float64),np.ones((len(Z),1))],axis=1);Y=np.eye(nc,dtype=np.float32)[y[ix[st:st+20000]]].astype(np.float64);A+=Q.T@Q;Bm+=Q.T@Y
 A.flat[::qdim+1]+=10.0;coef=np.linalg.solve(A,Bm)
 # output calibration on up to 50k train frames
 cal=ix[:50000];X=Xall[cal].astype(np.float32);Q=np.concatenate([poly.transform(xp.transform(xs.transform(X))).astype(np.float64),np.ones((len(X),1))],axis=1);P=Q@coef;mu=P.mean(0);sd=P.std(0)+1e-6
 def pred(W):return (np.concatenate([poly.transform(xp.transform(xs.transform(W))),np.ones((len(W),1))],axis=1)@coef-mu)/sd
 Zs=[pred(W).astype(np.float32) for W in Wval];E,El=pack([-z for z in Zs]);S=evalseq(E,El,seqids,slens,starts);acc=np.mean(np.argmin(S,1)==labix);top5=np.mean([labix[i] in np.argsort(S[i])[:5] for i in range(len(S))])
 print(tag,'pca',pcadim,'cap',cap,'qdim',qdim,'validation',acc,'top5',top5,'sec',time.time()-t0,flush=True)
 np.savez('/tmp/msw100-symbolic-'+tag+'-validation.npz',S=S,labs=np.array(labs),true=true)
 pickle.dump({'scaler':xs,'input_pca':xp,'poly':poly,'coef':coef,'mean':mu,'std':sd,'names':names,'pcadim':pcadim,'cap':cap},open('/tmp/msw100-symbolic-'+tag+'-model.pkl','wb'))
 del Xfit,A,Bm,coef;gc.collect()
t0=time.time()
for pcadim,cap,tag in [(96,180000,'tri96bias'),(64,360000,'tri64full360bias')]:
 try:run(pcadim,cap,tag)
 except Exception as e:print('FAILED',pcadim,cap,repr(e),flush=True)
