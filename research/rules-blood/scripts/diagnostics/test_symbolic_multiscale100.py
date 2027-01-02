# Multi-scale local+coarse-context symbolic posterior diagnostic.
# Tests whether long-range encoder-like evidence is missing from fixed ±100 ms windows.
import sys,json,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_teacher_rules as B
from build_rule_artifacts import readwav
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from numba import njit,prange
fc=pickle.load(open('/tmp/msw100-flux-frame-cache.pkl','rb'));rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-pieces-compositional.json'));basecache=pickle.load(open('/tmp/msw100-flux-base-cache.pkl','rb'));names=fc['tris'];yall=fc['yt'];segbyid={r['id']:r for r in art['provenance']['used_rows']}
def localwin(base,f,past=10,future=10):
 pad=np.pad(base,((past,future),(0,0)),mode='edge');cc=max(0,min(len(base)-1,f))+past
 return pad[cc-past:cc+future+1].reshape(-1)
def coarseavg(base,c,rad=2):
 a=max(0,c-rad);b=min(len(base),c+rad+1)
 if b<=a:a=max(0,min(len(base)-1,c));b=min(len(base),a+1)
 return base[a:b].mean(0)
def multifeat(base,f,mode):
 out=[localwin(base,f)]
 offs=[-40,-30,-20,20,30,40] if mode=='full' else [-40,-30,-20]
 for o in offs:out.append(coarseavg(base,f+o))
 if mode=='full':
  out.extend([base.mean(0),base.std(0)])
 else:
  z=base[:f+1];out.extend([z.mean(0),z.std(0)])
 return np.concatenate(out).astype(np.float32)
# reconstruct train frame refs in frame-cache order
refs=[]
for x in rows:
 if x['split']!='train' or x['id'] not in segbyid:continue
 for key,fa,fb in segbyid[x['id']]['segments']:
  for f in range(fa,fb):refs.append((x['id'],f))
assert len(refs)==len(yall)
def buildX(mode):
 X=np.empty((len(refs),len(multifeat(basecache[refs[0][0]]['base'].astype(np.float32),refs[0][1],mode))),dtype=np.float16)
 for i,(rid,f) in enumerate(refs):X[i]=multifeat(basecache[rid]['base'].astype(np.float32),f,mode)
 return X
def basefor(x):return B.uv_detail(readwav(x['path']),'uv','cep-energy')[0].astype(np.float32)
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
mp={p:i for i,p in enumerate(names)};labs=[];seqs=[]
for x in sorted(art['lexicon'],key=lambda z:z['label']):labs.append(x['label']);seqs.append([mp.get(k,0) for k in x['unit_keys']])
starts=np.zeros(len(seqs),dtype=np.int64);flat=[]
for j,s in enumerate(seqs):starts[j]=len(flat);flat.extend(s)
seqids=np.array(flat,dtype=np.int64);slens=np.array([len(x) for x in seqs],dtype=np.int64);val=[x for x in rows if x['split']=='validation'];true=np.array([x['label'] for x in val]);labix=np.array([labs.index(x) for x in true])
for mode in ['full','causal']:
 Xall=buildX(mode);cap=180000;per=cap//len(names);ixs=[]
 for c in range(len(names)):
  ix=np.where(yall==c)[0]
  if len(ix)>per:ix=ix[np.linspace(0,len(ix)-1,per).round().astype(int)]
  ixs.append(ix)
 ix=np.sort(np.concatenate(ixs));Xfit=Xall[ix].astype(np.float32);yfit=yall[ix];t0=time.time();print(mode,'inputdim',Xall.shape[1],flush=True)
 xs=StandardScaler().fit(Xfit);xp=PCA(n_components=64,random_state=0).fit(xs.transform(Xfit));poly=PolynomialFeatures(degree=2,include_bias=False);m=Ridge(alpha=10).fit(poly.fit_transform(xp.transform(xs.transform(Xfit))),np.eye(len(names),dtype=np.float32)[yfit])
 P=m.predict(poly.transform(xp.transform(xs.transform(Xfit))));mu=P.mean(0);sd=P.std(0)+1e-6
 Zs=[]
 for x in val:
  base=basefor(x);W=np.array([multifeat(base,f,mode) for f in range(len(base))],dtype=np.float32);Zs.append(((poly.transform(xp.transform(xs.transform(W)))@m.coef_.T+m.intercept_-mu)/sd).astype(np.float32))
 E,El=pack([-z for z in Zs]);S=evalseq(E,El,seqids,slens,starts);acc=np.mean(np.argmin(S,1)==labix);top5=np.mean([labix[i] in np.argsort(S[i])[:5] for i in range(len(S))]);print(mode,'validation',acc,'top5',top5,'sec',time.time()-t0,flush=True);np.savez('/tmp/msw100-symbolic-multiscale-'+mode+'-validation.npz',S=S,labs=np.array(labs),true=true)
