# Correctly segmented symbolic bridge diagnostic.
# Unlike the TDT-duration control, targets come from activation-center + spectral-flux acoustic
# feature intervals; token duration is never treated as acoustic duration.
import sys,json,numpy as np,time,collections
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_teacher_rules as B
from build_rule_artifacts import readwav
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from numba import njit,prange
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl')
art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-pieces-compositional.json'))
byid={x['id']:x for x in rows};trainrows=[byid[r['id']] for r in art['provenance']['used_rows'] if r['id'] in byid]
segbyid={r['id']:r for r in art['provenance']['used_rows']}
def basefor(x):return B.uv_detail(readwav(x['path']),'uv','cep-energy')[0]
def addwin(base,f,past=10,future=10):
 pad=np.pad(base,((past,future),(0,0)),mode='edge');cc=max(0,min(len(base)-1,f))+past
 return pad[cc-past:cc+future+1].reshape(-1)
def centerpiece(key):
 p=key.split('|');return p[1] if len(p)==3 else key
# collect acoustic-unit frame samples from train artifact provenance
t0=time.time();X=[];Y=[];rowdata={}
for r in trainrows:
 x=byid[r['id']];base=basefor(x);rowdata[r['id']]=base
 for key,fa,fb in segbyid[r['id']]['segments']:
  lab=centerpiece(key)
  for f in range(fa,fb):X.append(addwin(base,f));Y.append(lab)
X=np.array(X,dtype=np.float32);Y=np.array(Y)
# deterministic cap to keep first quadratic extraction tractable; preserve temporal order within rows
cap=180000
if len(X)>cap:
 ix=np.linspace(0,len(X)-1,cap).round().astype(int);Xf=X[ix];Yf=Y[ix]
else:Xf=X;Yf=Y
pieces=sorted(set(Yf));pidx={p:i for i,p in enumerate(pieces)};T=np.eye(len(pieces),dtype=np.float32)[[pidx[x] for x in Yf]]
print('train rows',len(trainrows),'frames',X.shape,'used',Xf.shape,'pieces',len(pieces),'sec',time.time()-t0,flush=True)
xs=StandardScaler().fit(Xf);xp=PCA(n_components=32,random_state=0).fit(xs.transform(Xf));poly=PolynomialFeatures(degree=2,include_bias=False);rg=Ridge(alpha=10).fit(poly.fit_transform(xp.transform(xs.transform(Xf))),T)
Ptr=rg.predict(poly.transform(xp.transform(xs.transform(Xf))));mu=Ptr.mean(0);sd=Ptr.std(0)+1e-6
import pickle;pickle.dump({'scaler':xs,'input_pca':xp,'poly':poly,'ridge':rg,'mean':mu,'std':sd,'pieces':pieces},open('/tmp/msw100-flux-piece-model.pkl','wb'))
print('fit sec',time.time()-t0,flush=True)
def scorebase(base):
 W=np.array([addwin(base,f) for f in range(len(base))],dtype=np.float32);S=rg.predict(poly.transform(xp.transform(xs.transform(W))));return ((S-mu)/sd).astype(np.float32)
# validation oracle-boundary frame accuracy using the same extraction method against validation traces
val=[x for x in rows if x['split']=='validation']
try:
 units,lex,used,missing=B.extract_segments(val,'/tmp/msw-teacher-traces-msw100-validation-activations/beam1/validation0',method='activation-center-flux',unit_context='tri',unit_space='pieces',normalize_mode='uv',feature_mode='cep-energy',delta_mode='segment')
 correct=total=0;rowfrac=[]
 byvalid={x['id']:x for x in val}
 for r in used:
  x=byvalid[r['id']];base=basefor(x);S=scorebase(base);pred=np.argmax(S,1);nn=tt=0
  for key,fa,fb in r['segments']:
   lab=pidx.get(centerpiece(key),-1)
   if lab>=0:
    for f in range(fa,min(fb,len(base))):correct+=int(pred[f]==lab);total+=1;nn+=int(pred[f]==lab);tt+=1
  if tt:rowfrac.append(nn/tt)
 print('validation oracle-segment frame acc',correct/max(1,total),'mean row frac',np.mean(rowfrac),'rows',len(rowfrac),'missing',len(missing),'sec',time.time()-t0,flush=True)
except Exception as e:print('validation frame eval failed',repr(e),flush=True)
# decode validation active feature sequences against canonical piece sequences with generalized DTW.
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
labs=[];seqs=[]
for x in sorted(art['lexicon'],key=lambda z:z['label']):
 lab=x['label']
 labs.append(lab);seqs.append([pidx.get(p.casefold(),0) for p in x['pieces']])
starts=np.zeros(len(seqs),dtype=np.int64);flat=[]
for j,s in enumerate(seqs):starts[j]=len(flat);flat.extend(s)
seqids=np.array(flat,dtype=np.int64);slens=np.array([len(x) for x in seqs],dtype=np.int64)
Es=[];validval=[]
for x in val:
 base=basefor(x);Es.append(scorebase(base));validval.append(x)
E,El=pack(Es);S=evalseq(-E,El,seqids,slens,starts);true=np.array([x['label'] for x in validval]);labix=np.array([labs.index(x) for x in true]);acc=np.mean(np.argmin(S,1)==labix);top5=np.mean([labix[i] in np.argsort(S[i])[:5] for i in range(len(S))]);print('flux piece posterior dtw validation',acc,'top5',top5,'sec',time.time()-t0,flush=True)
np.savez('/tmp/msw100-flux-piece-posterior-validation.npz',S=S,labs=np.array(labs),true=true)
