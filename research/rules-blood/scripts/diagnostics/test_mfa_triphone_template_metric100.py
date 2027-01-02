# Metric controls for explicit compositional triphone templates.
import sys,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_teacher_rules as B
from build_rule_artifacts import readwav
from numba import njit,prange
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');val=[x for x in rows if x['split']=='validation'];art=pickle.load(open('/tmp/msw100-explicit-triphone-templates.pkl','rb'));templates=art['templates'];labs=[x['label'] for x in templates];fc=pickle.load(open('/tmp/msw100-flux-frame-cache.pkl','rb'))
def basefor(x):return B.uv_detail(readwav(x['path']),'uv','cep-energy')[0]
def pack(feats,maxlen=180):
 x=np.zeros((len(feats),maxlen,feats[0].shape[1]),dtype=np.float32);l=np.zeros(len(feats),dtype=np.int64)
 for i,f in enumerate(feats):n=min(len(f),maxlen);l[i]=n;x[i,:n]=f[:n]
 return x,l
@njit(cache=True)
def wdtw(a,b,var,floor):
 n=len(a);m=len(b);d=a.shape[1];prev=np.full(m+1,1e100);cur=np.empty(m+1);prev[0]=0.0
 for i in range(1,n+1):
  cur[0]=1e100
  for j in range(1,m+1):
   c=0.0
   for k in range(d):
    z=a[i-1,k]-b[j-1,k];c+=z*z/(var[k]+floor)
   best=prev[j]
   if cur[j-1]<best:best=cur[j-1]
   if prev[j-1]<best:best=prev[j-1]
   cur[j]=best+c
  for j in range(m+1):prev[j]=cur[j]
 return prev[m]/(n+m)
@njit(parallel=True,cache=True)
def evalw(X,L,T,TL,var,floor):
 out=np.empty((len(L),len(TL)))
 for i in prange(len(L)):
  for j in range(len(TL)):out[i,j]=wdtw(X[i,:L[i]],T[j,:TL[j]],var,floor)
 return out
# global central-frame variance: recover center frames from cache
Xf=fc['X'][:200000].astype(np.float32).reshape(-1,21,15)[:,10,:];var=Xf.var(0).astype(np.float32)+1e-4
feats=[basefor(x) for x in val];X,L=pack(feats);T,TL=pack([x['frames'].astype(np.float32) for x in templates]);true=np.array([x['label'] for x in val]);ix=np.array([labs.index(x) for x in true])
for floor in [0.001,0.01,0.1,1.0]:
 t=time.time();D=evalw(X,L,T,TL,var,floor);print('globalvar floor',floor,'validation',np.mean(np.argmin(D,1)==ix),'top5',np.mean([ix[i] in np.argsort(D[i])[:5] for i in range(len(D))]),'sec',time.time()-t,flush=True)
# cosine control via existing band kernel
from dtw_numba import dtw_matrix_band
for cos in [False,True]:
 D=dtw_matrix_band(X,L,T,TL,0,cos);print('cos' if cos else 'sq','validation',np.mean(np.argmin(D,1)==ix),'top5',np.mean([ix[i] in np.argsort(D[i])[:5] for i in range(len(D))]),flush=True)
