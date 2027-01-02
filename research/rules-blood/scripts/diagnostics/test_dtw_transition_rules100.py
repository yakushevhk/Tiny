# Explicit DTW transition/duration rules ablation: insertion/deletion penalties and path-length normalization.
# Pure deterministic sequence rules; validation-only measurement, no hidden inference.
import sys,pickle,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import importlib.util
from numba import njit,prange
spec=importlib.util.spec_from_file_location('HB','/home/ubuntu/repos/Tiny/research/rules-blood/scripts/build_hybrid_msw100_variance_rules.py');HB=importlib.util.module_from_spec(spec);spec.loader.exec_module(HB)
@njit(cache=True)
def dtw_pen(a,b,var,floor,band,pen,normmode):
 n=len(a);m=len(b);d=a.shape[1];inf=1e100;cost=np.full((n+1,m+1),inf);cost[0,0]=0.0;steps=np.zeros((n+1,m+1))
 for i in range(1,n+1):
  center=(i*m)//n;lo=center-band;hi=center+band+1
  if band<=0:lo=1;hi=m
  if lo<1:lo=1
  if hi>m:hi=m
  for j in range(lo,hi+1):
   c=0.0
   for k in range(d):
    z=a[i-1,k]-b[j-1,k];c+=z*z/(var[j-1,k]+floor)
   c/=d
   best=cost[i-1,j]+pen;st=steps[i-1,j]+1
   if cost[i,j-1]+pen<best:best=cost[i,j-1]+pen;st=steps[i,j-1]+1
   if cost[i-1,j-1]<best:best=cost[i-1,j-1];st=steps[i-1,j-1]+1
   cost[i,j]=best+c;steps[i,j]=st
 den=(n+m)
 if normmode==1:den=steps[n,m]*2
 return cost[n,m]/den
@njit(parallel=True,cache=True)
def evalpen(X,Xl,T,Tl,V,floor,band,pen,normmode):
 out=np.empty((len(Xl),len(Tl)))
 for ii in prange(len(Xl)):
  a=X[ii,:Xl[ii]]
  for j in range(len(Tl)):out[ii,j]=dtw_pen(a,T[j,:Tl[j]],V[j,:Tl[j]],floor,band,pen,normmode)
 return out
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');feats=pickle.load(open('/tmp/msw100-alltrain-speech-feats.pkl','rb'))
art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-hybrid-variance.json'))
templates=art['templates'];labs=[x['label'] for x in templates];true=np.array([x['label'] for x in rows]);labix=np.array([labs.index(x) for x in true]);vaidx=np.array([i for i,x in enumerate(rows) if x['split']=='validation'])
Xva,Lva=HB.packfixed([feats[i] for i in vaidx],120);T,TL=HB.packfixed([np.array(x['frames'],dtype=np.float64) for x in templates],120);V,_=HB.packfixed([np.array(x['variance'],dtype=np.float64) for x in templates],120)
zt=np.load('/tmp/msw100-teacher-var-validation.npz',allow_pickle=True);St=zt['S'];t0=time.time()
for normmode in [0,1]:
 for pen in [0.0,.001,.003,.01,.03]:
  S=evalpen(Xva,Lva,T,TL,V,.3,8,pen,normmode);acc=np.mean(np.argmin(S,1)==labix[vaidx]);top5=np.mean([labix[vaidx][i] in np.argsort(S[i])[:5] for i in range(len(vaidx))])
  combos=[]
  for tw in [.2,.3,.4]:
   Zs=HB.zrows(S);Zt=HB.zrows(St);pred=np.argmin((1-tw)*Zs+tw*Zt,1);combos.append((float(np.mean(pred==labix[vaidx])),tw))
  print('norm',normmode,'pen',pen,'acc',acc,'top5',top5,'combo',max(combos),'sec',time.time()-t0,flush=True)
