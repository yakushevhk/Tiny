# Explicit symbolic bridge decoding diagnostic: quadratic frame piece scores + generalized DTW
# over exact teacher-derived BPE piece sequences. No neural/sequence classifier in the decoder.
import sys,json,numpy as np,time,os,collections
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_teacher_rules as TM
from build_rule_artifacts import readwav
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from numba import njit,prange
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl')
def loadone(splitdir,x,offset=-22.0,past=10,future=10):
 fp=f'{splitdir}/{x["id"]}.final.json'
 if not os.path.exists(fp):return None
 meta=json.load(open(fp));ev=meta.get('forced_events',[])
 base,a,btrim=TM.uv_detail_loose_energy(readwav(x['path']));pad=np.pad(base,((past,future),(0,0)),mode='edge');X=[];Y=[]
 for e in ev:
  if e.get('blank'):continue
  st=int(e['frame']);en=st+max(1,int(e.get('duration',1)))
  for q in range(st,en):
   c=int(round(q*4+offset-a));cc=max(0,min(len(base)-1,c))+past
   X.append(pad[cc-past:cc+future+1].reshape(-1));Y.append(e['piece'])
 if len(X)<2:return None
 seq=tuple(e['piece'] for e in ev if not e.get('blank'))
 return {'label':x['label'],'X':np.array(X),'Y':np.array(Y),'seq':seq}
def collect(rr,sd):
 out=[]
 for x in rr:
  z=loadone(sd,x)
  if z is not None:out.append(z)
 return out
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
def eval_scores(E,El,Eoff,seqs,slens,starts):
 out=np.empty((len(El),len(slens)))
 for ii in prange(len(El)):
  n=El[ii]
  for j in range(len(slens)):
   m=slens[j];cost=np.empty((n,m))
   for a in range(n):
    for b in range(m):cost[a,b]=E[ii,Eoff[ii]+a,seqs[starts[j]+b]]
   out[ii,j]=gdtw(cost)
 return out
# numba cannot use padded jagged arrays directly; flatten rows in fixed max matrix instead
@njit(parallel=True,cache=True)
def eval_scores_fixed(E,El,seqs,slens,starts):
 out=np.empty((len(El),len(slens)))
 for ii in prange(len(El)):
  n=El[ii]
  for j in range(len(slens)):
   m=slens[j];cost=np.empty((n,m))
   for a in range(n):
    for b in range(m):cost[a,b]=E[ii,a,seqs[starts[j]+b]]
   out[ii,j]=gdtw(cost)
 return out
def packarr(xs):
 lens=np.array([len(x) for x in xs]);m=max(lens);d=xs[0].shape[1];arr=np.zeros((len(xs),m,d),dtype=np.float32)
 for i,x in enumerate(xs):arr[i,:len(x)]=x
 return arr,lens
t0=time.time();train=[x for x in rows if x['split']=='train'];val=[x for x in rows if x['split']=='validation'];tr=collect(train,'/tmp/msw-teacher-traces-msw100-alltrain-activations/beam1/train0');va=collect(val,'/tmp/msw-teacher-traces-msw100-validation-activations/beam1/validation0')
Xtr=np.concatenate([z['X'] for z in tr]);ytr=np.concatenate([z['Y'] for z in tr]);pieces=sorted(set(ytr));pidx={p:i for i,p in enumerate(pieces)};Ytr=np.eye(len(pieces),dtype=np.float32)[[pidx[x] for x in ytr]]
xs=StandardScaler().fit(Xtr);xp=PCA(n_components=32,random_state=0).fit(xs.transform(Xtr));poly=PolynomialFeatures(degree=2,include_bias=False);rg=Ridge(alpha=10).fit(poly.fit_transform(xp.transform(xs.transform(Xtr))),Ytr)
# output calibration: column standardize regression scores using train predictions
Ptr=rg.predict(poly.transform(xp.transform(xs.transform(Xtr))));mu=Ptr.mean(0);sd=Ptr.std(0)+1e-6
def scoreseq(z):
 S=rg.predict(poly.transform(xp.transform(xs.transform(z['X']))));return ((S-mu)/sd).astype(np.float32)
# canonical most common exact forced piece sequence per word
lex=[]
for lab in sorted(set(x['label'] for x in rows)):
 c=collections.Counter(z['seq'] for z in tr if z['label']==lab);seq=list(c.most_common(1)[0][0]) if c else ['<unk>'];lex.append({'label':lab,'seq':[pidx.get(p,0) for p in seq]})
starts=np.zeros(len(lex),dtype=np.int64);allseq=[]
for j,x in enumerate(lex):starts[j]=len(allseq);allseq.extend(x['seq'])
seqs=np.array(allseq,dtype=np.int64);slens=np.array([len(x['seq']) for x in lex],dtype=np.int64);labs=[x['label'] for x in lex];true=np.array([z['label'] for z in va]);labix=np.array([labs.index(x) for x in true])
E,El=packarr([scoreseq(z) for z in va]);print('rows',len(tr),len(va),'pieces',len(pieces),'E',E.shape,'sec',time.time()-t0,flush=True)
# negate score as cost; shift irrelevant per-frame but keeps positive ranges for diagnostics
S=eval_scores_fixed(-E,El,seqs,slens,starts);pred=np.argmin(S,1);acc=np.mean(pred==labix);top5=np.mean([labix[i] in np.argsort(S[i])[:5] for i in range(len(S))]);print('piece-score dtw validation',acc,'top5',top5,'sec',time.time()-t0,flush=True);np.savez('/tmp/msw100-alltrain-piece-posterior-dtw-validation.npz',S=S,labs=np.array(labs),true=true)
# fusion with acoustic DTW baseline
try:
 base=np.load('/tmp/msw100-speech-var-ez-validation.npz',allow_pickle=True);Ss=base['S'];zz=(Ss-Ss.mean(1,keepdims=True))/(Ss.std(1,keepdims=True)+1e-9);sp=(S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9);res=[]
 for w in np.linspace(0,1,21):res.append((np.mean(np.argmin((1-w)*zz+w*sp,1)==labix),w))
 print('fusion acoustic+pieceposterior',sorted(res,reverse=True)[:6],flush=True)
except Exception as e:print('fusion skip',e,flush=True)
