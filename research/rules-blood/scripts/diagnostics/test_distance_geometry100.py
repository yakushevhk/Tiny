# Explicit frame-distance geometry ablation: cosine/normalized correlation vs Euclidean cepstral cost.
import sys,pickle,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import importlib.util
from numba import njit,prange
spec=importlib.util.spec_from_file_location('HB','/home/ubuntu/repos/Tiny/research/rules-blood/scripts/build_hybrid_msw100_variance_rules.py');HB=importlib.util.module_from_spec(spec);spec.loader.exec_module(HB)
@njit(cache=True)
def framecost(x,y,mode):
 if mode==0:
  c=0.0
  for k in range(len(x)):
   d=x[k]-y[k];c+=d*d
  return c/len(x)
 if mode==1:
  dot=0.0;nx=0.0;ny=0.0
  for k in range(len(x)):dot+=x[k]*y[k];nx+=x[k]*x[k];ny+=y[k]*y[k]
  return 1.0-dot/(np.sqrt(nx*ny)+1e-9)
 # mode2: separate base/delta cosine, scalar energy/zcr squared
 c=0.0
 for a,b in [(0,13),(15,28)]:
  dot=0.0;nx=0.0;ny=0.0
  for k in range(a,b):dot+=x[k]*y[k];nx+=x[k]*x[k];ny+=y[k]*y[k]
  c+=1.0-dot/(np.sqrt(nx*ny)+1e-9)
 for k in range(13,15):
  d=x[k]-y[k];c+=d*d
 return c/15.0
@njit(cache=True)
def dtwo(a,b,band,mode):
 n=len(a);m=len(b);inf=1e100;cost=np.full((n+1,m+1),inf);cost[0,0]=0.0
 for i in range(1,n+1):
  center=(i*m)//n;lo=center-band;hi=center+band+1
  if band<=0:lo=1;hi=m
  if lo<1:lo=1
  if hi>m:hi=m
  for j in range(lo,hi+1):
   c=framecost(a[i-1],b[j-1],mode);best=cost[i-1,j]
   if cost[i,j-1]<best:best=cost[i,j-1]
   if cost[i-1,j-1]<best:best=cost[i-1,j-1]
   cost[i,j]=best+c
 return cost[n,m]/(n+m)
@njit(parallel=True,cache=True)
def evalg(X,Xl,T,Tl,band,mode):
 out=np.empty((len(Xl),len(Tl)))
 for ii in prange(len(Xl)):
  for j in range(len(Tl)):out[ii,j]=dtwo(X[ii,:Xl[ii]],T[j,:Tl[j]],band,mode)
 return out
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');feats=pickle.load(open('/tmp/msw100-alltrain-speech-feats.pkl','rb'))
art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-hybrid-variance.json'));templates=art['templates'];labs=[x['label'] for x in templates];true=np.array([x['label'] for x in rows]);labix=np.array([labs.index(x) for x in true]);vaidx=np.array([i for i,x in enumerate(rows) if x['split']=='validation'])
X,L=HB.packfixed([feats[i] for i in vaidx],120);T,TL=HB.packfixed([np.array(x['frames'],dtype=np.float64) for x in templates],120);t0=time.time()
for mode in [0,1,2]:
 S=evalg(X,L,T,TL,8,mode);acc=np.mean(np.argmin(S,1)==labix[vaidx]);top5=np.mean([labix[vaidx][i] in np.argsort(S[i])[:5] for i in range(len(vaidx))]);print('mode',mode,'acc',acc,'top5',top5,'scale',S.mean(),'sec',time.time()-t0,flush=True)
