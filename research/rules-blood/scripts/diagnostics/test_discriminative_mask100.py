# Validation-only discriminative temporal/feature mask experiment for variance-weighted speech DTW.
import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
from build_rule_artifacts import dtw_path
from numba import njit,prange
# import exact feature builder without executing main
import importlib.util
spec=importlib.util.spec_from_file_location('HB','/home/ubuntu/repos/Tiny/research/rules-blood/scripts/build_hybrid_msw100_variance_rules.py');HB=importlib.util.module_from_spec(spec);spec.loader.exec_module(HB)
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl');art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-train80-hybrid-variance.json'))
t0=time.time();mean=np.array(art['frontend_train_mean']);scales=np.array(art['frontend_train_scales']);feats=[HB.speech_feature(x,mean,scales,art['frontend_ema_alpha']) for x in rows]
templates=[np.array(x['frames'],float) for x in art['templates']];vars=[np.array(x['variance'],float) for x in art['templates']];labs=[x['label'] for x in art['templates']]
# nearest competitor discriminative map per template
masks=[]
for j,a in enumerate(templates):
 bestk=None;bestd=1e100;bestpath=None
 for k,b in enumerate(templates):
  if k==j:continue
  pi,pj,d=dtw_path(a,b)
  if d<bestd:bestd=d;bestk=k;bestpath=(pi,pj,b)
 disc=np.zeros_like(a)+1e-9;cnt=np.zeros(len(a))+1e-9
 pi,pj,b=bestpath
 for x,y in zip(pi,pj):disc[x]+=(a[x]-b[y])**2;cnt[x]+=1
 disc=disc/cnt[:,None]
 # normalize per dimension to [roughly unit scale]
 disc=disc/(disc.mean(0)+1e-9)
 masks.append(disc)
print('built masks sec',time.time()-t0,flush=True)
@njit(cache=True)
def dtw_mask_one(a,b,var,mask,floor,lam,band):
 n=len(a);m=len(b);d=a.shape[1];inf=1e100;cost=np.full((n+1,m+1),inf);cost[0,0]=0.0
 for i in range(1,n+1):
  center=(i*m)//n;lo=center-band;hi=center+band+1
  if band<=0:lo=1;hi=m
  if lo<1:lo=1
  if hi>m:hi=m
  for j in range(lo,hi+1):
   c=0.0
   for k in range(d):
    z=a[i-1,k]-b[j-1,k];c+=(1+lam*mask[j-1,k])*z*z/(var[j-1,k]+floor)
   c/=d
   best=cost[i-1,j]
   if cost[i,j-1]<best:best=cost[i-1,j-1]
   if cost[i-1,j-1]<best:best=cost[i-1,j-1]
   cost[i,j]=best+c
 return cost[n,m]/(n+m)
@njit(parallel=True,cache=True)
def eval_mask(X,Xl,T,Tl,V,M,floor,lam,band):
 out=np.empty((len(Xl),len(Tl)))
 for ii in prange(len(Xl)):
  a=X[ii,:Xl[ii]]
  for j in range(len(Tl)):out[ii,j]=dtw_mask_one(a,T[j,:Tl[j]],V[j,:Tl[j]],M[j,:Tl[j]],floor,lam,band)
 return out
validx=[i for i,x in enumerate(rows) if x['split']=='validation']
X,Xl=HB.packfixed([feats[i] for i in validx],120);T,Tl=HB.packfixed(templates,120);V,_=HB.packfixed(vars,120);M,_=HB.packfixed(masks,120)
true=[rows[i]['label'] for i in validx]
for lam in [0,.25,.5,1,2,4,8]:
 S=eval_mask(X,Xl,T,Tl,V,M,.3,lam,8);pred=np.argmin(S,1);acc=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);top5=sum(true[i] in [labs[x] for x in np.argsort(S[i])[:5]] for i in range(len(true)))/len(true)
 print('lam',lam,'acc',acc,'top5',top5,'sec',time.time()-t0,flush=True)
 if lam in [0,.5,1,2]:np.savez(f'/tmp/msw100-speech-mask-lam{lam}.npz',S=S,labs=np.array(labs),true=np.array(true))
