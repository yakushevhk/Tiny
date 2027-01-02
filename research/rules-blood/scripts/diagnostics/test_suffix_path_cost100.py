# Alignment-aware suffix emphasis: unlike temporal end weighting, compute baseline DTW path first
# and only then add the cost along the aligned template suffix. Validation-only diagnostic.
import sys,pickle,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import importlib.util
from numba import njit,prange
spec=importlib.util.spec_from_file_location('HB','/home/ubuntu/repos/Tiny/research/rules-blood/scripts/build_hybrid_msw100_variance_rules.py');HB=importlib.util.module_from_spec(spec);spec.loader.exec_module(HB)
@njit(cache=True)
def pathcost(a,b,var,floor,band,suffixfrac):
 n=len(a);m=len(b);d=a.shape[1];inf=1e100;cost=np.full((n+1,m+1),inf);cost[0,0]=0.0;parent=np.zeros((n+1,m+1),dtype=np.uint8)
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
   best=cost[i-1,j];pm=1
   if cost[i,j-1]<best:best=cost[i,j-1];pm=2
   if cost[i-1,j-1]<best:best=cost[i-1,j-1];pm=3
   cost[i,j]=best+c;parent[i,j]=pm
 i=n;j=m;full=0.0;fs=0;suf=0.0;ss=0;cut=int(np.floor(m*(1.0-suffixfrac)))
 while i>0 and j>0:
  c=0.0
  for k in range(d):
   z=a[i-1,k]-b[j-1,k];c+=z*z/(var[j-1,k]+floor)
  c/=d;full+=c;fs+=1
  if j-1>=cut:suf+=c;ss+=1
  pm=parent[i,j]
  if pm==1:i-=1
  elif pm==2:j-=1
  else:i-=1;j-=1
 if ss==0:ss=1
 return cost[n,m]/(n+m),suf/ss
@njit(parallel=True,cache=True)
def evalsuffix(X,Xl,T,Tl,V,floor,band,suffixfrac):
 out=np.empty((len(Xl),len(Tl),2))
 for ii in prange(len(Xl)):
  a=X[ii,:Xl[ii]]
  for j in range(len(Tl)):out[ii,j,0],out[ii,j,1]=pathcost(a,T[j,:Tl[j]],V[j,:Tl[j]],floor,band,suffixfrac)
 return out
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');feats=pickle.load(open('/tmp/msw100-alltrain-speech-feats.pkl','rb'))
art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-hybrid-variance.json'));templates=art['templates'];labs=[x['label'] for x in templates];true=np.array([x['label'] for x in rows]);labix=np.array([labs.index(x) for x in true]);vaidx=np.array([i for i,x in enumerate(rows) if x['split']=='validation'])
X,L=HB.packfixed([feats[i] for i in vaidx],120);T,TL=HB.packfixed([np.array(x['frames'],dtype=np.float64) for x in templates],120);V,_=HB.packfixed([np.array(x['variance'],dtype=np.float64) for x in templates],120)
zt=np.load('/tmp/msw100-teacher-var-validation.npz',allow_pickle=True);St=zt['S'];t0=time.time()
for frac in [.25,.4,.6]:
 R=evalsuffix(X,L,T,TL,V,.3,8,frac);base=R[:,:,0];suf=R[:,:,1];print('frac',frac,'computed',time.time()-t0,'suffixscale',suf.mean(),base.mean(),flush=True)
 for lam in [0,.05,.1,.2,.4,1.0]:
  S=base+lam*suf;acc=np.mean(np.argmin(S,1)==labix[vaidx]);combos=[]
  for tw in [.2,.3,.4]:
   Z=(1-tw)*HB.zrows(S)+tw*HB.zrows(St);combos.append((float(np.mean(np.argmin(Z,1)==labix[vaidx])),tw))
  print('frac',frac,'lam',lam,'acc',acc,'combo',max(combos),flush=True)
np.savez('/tmp/msw100-suffixpath-validation.npz',base=base,suf=suf,labs=np.array(labs),true=true[vaidx])
