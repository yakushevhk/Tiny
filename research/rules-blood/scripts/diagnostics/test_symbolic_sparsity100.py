# Sparsification control for the explicit quadratic symbolic posterior map.
import sys,json,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_teacher_rules as B
from build_rule_artifacts import readwav
from numba import njit,prange
m=pickle.load(open('/tmp/msw100-symbolic-tri64-model.pkl','rb'));rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-pieces-compositional.json'));xs=m['scaler'];xp=m['input_pca'];poly=m['poly'];mu=m['mean'];sd=m['std'];names=m['names']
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
mp={p:i for i,p in enumerate(names)};labs=[];seqs=[]
for x in sorted(art['lexicon'],key=lambda z:z['label']):labs.append(x['label']);seqs.append([mp.get(k,0) for k in x['unit_keys']])
starts=np.zeros(len(seqs),dtype=np.int64);flat=[]
for j,s in enumerate(seqs):starts[j]=len(flat);flat.extend(s)
seqids=np.array(flat,dtype=np.int64);slens=np.array([len(x) for x in seqs],dtype=np.int64);val=[x for x in rows if x['split']=='validation'];Ws=[]
for x in val:
 base=basefor(x);Ws.append(np.array([addwin(base,f) for f in range(len(base))],dtype=np.float32))
true=np.array([x['label'] for x in val]);labix=np.array([labs.index(x) for x in true]);Q=[poly.transform(xp.transform(xs.transform(W))) for W in Ws];t0=time.time();coef0=m['ridge'].coef_
def evaluate(coef,tag):
 Zs=[]
 for q in Q:
  # sklearn layout target x feature; prediction = q @ coef.T + intercept omitted because mu calibration absorbs constant
  Zs.append((q@coef.T+m['ridge'].intercept_-mu)/sd)
 E,El=pack([-z.astype(np.float32) for z in Zs]);S=evalseq(E,El,seqids,slens,starts);print(tag,'validation',np.mean(np.argmin(S,1)==labix),'top5',np.mean([labix[i] in np.argsort(S[i])[:5] for i in range(len(S))]),'sec',time.time()-t0,flush=True)
evaluate(coef0,'dense100%')
a=np.abs(coef0)
for frac in [.5,.25,.1,.05,.01,.005,.001]:
 k=max(1,int(round(a.size*frac)));thr=np.partition(a.ravel(),-k)[-k];coef=coef0*(a>=thr);evaluate(coef,f'global-top{frac}')
for frac in [.5,.25,.1,.05,.01]:
 k=max(1,int(round(a.shape[1]*frac)));coef=np.zeros_like(coef0)
 for c in range(a.shape[0]):
  ix=np.argpartition(a[c],-k)[-k:];coef[c,ix]=coef0[c,ix]
 evaluate(coef,f'perclass-top{frac}')
