# Validation-only final-piece evidence experiment. DTW alignment is computed first, then aligned cost
# in the template region corresponding to final teacher piece units is added as selective evidence.
import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_teacher_rules as TM
import build_teacher_rules as B
from build_rule_artifacts import readwav
from numba import njit,prange
B.uv_detail=TM.uv_detail_loose_energy
@njit(cache=True)
def path_costs(a,b,endstart):
 n=len(a);m=len(b);d=a.shape[1];inf=1e100;cost=np.full((n+1,m+1),inf);cost[0,0]=0.0
 for i in range(1,n+1):
  for j in range(1,m+1):
   c=0.0
   for k in range(d):
    z=a[i-1,k]-b[j-1,k];c+=z*z
   best=cost[i-1,j]
   if cost[i,j-1]<best:best=cost[i,j-1]
   if cost[i-1,j-1]<best:best=cost[i-1,j-1]
   cost[i,j]=best+c
 i=n;j=m;ec=0.0;en=0
 while i>0 and j>0:
  if j>=endstart:
   c=0.0
   for k in range(d):
    z=a[i-1,k]-b[j-1,k];c+=z*z
   ec+=c/d;en+=1
  a0=cost[i-1,j-1];a1=cost[i-1,j];a2=cost[i,j-1]
  if a0<=a1 and a0<=a2:i-=1;j-=1
  elif a1<=a2:j-=1
  else:i-=1
 return cost[n,m]/(n+m),ec/max(1,en),en
@njit(parallel=True,cache=True)
def eval_end(X,Xl,T,Tl,endstarts):
 nt=len(Xl);np_=len(Tl);whole=np.empty((nt,np_));endc=np.empty((nt,np_));cov=np.empty((nt,np_))
 for ii in prange(nt):
  a=X[ii,:Xl[ii]]
  for j in range(np_):
   w,e,n=path_costs(a,T[j,:Tl[j]],endstarts[j]);whole[ii,j]=w;endc[ii,j]=e;cov[ii,j]=n
 return whole,endc,cov
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');validx=[i for i,x in enumerate(rows) if x['split']=='validation'];true=[rows[i]['label'] for i in validx]
art=json.load(open('/tmp/rules-msw100-alltrain-pieces-compositional.json'));units=art['units'];templates=[];ends=[]
for x in art['lexicon']:
 frames=np.array(x['frames'],float);templates.append({'label':x['label'],'frames':frames})
 # frame ranges are deterministic concatenation of the same unit prototypes used in the artifact
 keys=x.get('unit_keys') or []
 if not keys:ends.append(len(frames));continue
 # final one/two units are evaluated outside by shifting endstart; here store cumulative lengths in a side array encoded negative? simpler use final one below
 lens=[]
 for k in keys:
  lens.append(len(np.array(units[k]['frames'],float)))
 x['unit_frame_lengths']=lens
 ends.append(len(frames)-lens[-1])
# validation features
t0=time.time();feats=[None]*len(rows)
for i in validx:feats[i]=B.uv_detail(readwav(rows[i]['path']),'uv','cep-energy')[0]
from dtw_numba import pack
X,Xl=pack([feats[i] for i in validx],maxlen=200);T,Tl=pack([x['frames'] for x in templates],maxlen=200);endstarts=np.array(ends,dtype=np.int64)
W,E,C=eval_end(X,Xl,T,Tl,endstarts);labs=[x['label'] for x in templates]
print('computed',W.shape,'sec',time.time()-t0,'baseacc',np.mean([true[i]==labs[j] for i,j in enumerate(np.argmin(W,1))]),flush=True)
# fusion with speech and full piece DTW. z-score rows for comparable scale.
zs=np.load('/tmp/msw100-alltrain-k1-validation.npz',allow_pickle=True);Ss=zs['S']
def zr(A):return (A-A.mean(1,keepdims=True))/(A.std(1,keepdims=True)+1e-9)
for wt in [0,.3]:
 for lam in [0,.25,.5,1,2,4]:
  Zraw=W+lam*E
  if wt>0:Z=(1-wt)*zr(Ss)+wt*zr(Zraw)
  else:Z=Zraw
  pred=np.argmin(Z,1);acc=np.mean([true[i]==labs[j] for i,j in enumerate(pred)])
  print('teacherweight',wt,'endlambda',lam,'acc',acc,'sec',time.time()-t0,flush=True)
np.savez('/tmp/msw100-finalpiece-validation.npz',W=W,E=E,C=C,labs=np.array(labs),true=np.array(true))
