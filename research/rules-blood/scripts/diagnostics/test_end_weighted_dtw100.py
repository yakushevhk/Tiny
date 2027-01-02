# Validation-only temporal-weighting experiment: emphasize word endings where many Russian morphological confusions occur.
import sys,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_causal_speech_rules as C
import importlib.util
from build_rule_artifacts import dba
from numba import njit,prange
spec=importlib.util.spec_from_file_location('HB','/home/ubuntu/repos/Tiny/research/rules-blood/scripts/build_hybrid_msw100_variance_rules.py');HB=importlib.util.module_from_spec(spec);spec.loader.exec_module(HB)
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');feats=pickle.load(open('/tmp/msw100-alltrain-speech-feats.pkl','rb'))
@njit(cache=True)
def dtw_time_one(a,b,var,floor,band,lastfrac,endweight):
 n=len(a);m=len(b);d=a.shape[1];inf=1e100;cost=np.full((n+1,m+1),inf);cost[0,0]=0.0;wsum=0.0
 for j in range(1,m+1):
  pos=(j-1)/max(1,m-1);wsum+=1.0+(endweight-1.0)*(1.0 if pos>=1.0-lastfrac else 0.0)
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
   pos=(j-1)/max(1,m-1);c*=1.0+(endweight-1.0)*(1.0 if pos>=1.0-lastfrac else 0.0)
   best=cost[i-1,j]
   if cost[i,j-1]<best:best=cost[i,j-1]
   if cost[i-1,j-1]<best:best=cost[i-1,j-1]
   cost[i,j]=best+c
 return cost[n,m]/((n+m)*wsum/max(1,m))
@njit(parallel=True,cache=True)
def eval_time(X,Xl,T,Tl,V,floor,band,lastfrac,endweight):
 out=np.empty((len(Xl),len(Tl)))
 for ii in prange(len(Xl)):
  a=X[ii,:Xl[ii]]
  for j in range(len(Tl)):out[ii,j]=dtw_time_one(a,T[j,:Tl[j]],V[j,:Tl[j]],floor,band,lastfrac,endweight)
 return out
t0=time.time();labels=sorted(set(x['label'] for x in rows));templates=[]
for lab in labels:
 ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab];cen=dba([feats[i] for i in ids],iters=4);var=HB.template_variance(feats,ids,cen);templates.append({'label':lab,'frames':cen,'variance':var})
print('templates sec',time.time()-t0,flush=True)
validx=[i for i,x in enumerate(rows) if x['split']=='validation'];true=[rows[i]['label'] for i in validx]
X,Xl=HB.packfixed([feats[i] for i in validx],120);T,Tl=HB.packfixed([x['frames'] for x in templates],120);V,_=HB.packfixed([x['variance'] for x in templates],120)
zt=np.load('/tmp/msw100-teacher-var-validation.npz',allow_pickle=True);St=zt['S']
def zr(A):return (A-A.mean(1,keepdims=True))/(A.std(1,keepdims=True)+1e-9)
for lastfrac in [.2,.3,.5]:
 for ew in [1.0,1.5,2.0,4.0]:
  S=eval_time(X,Xl,T,Tl,V,.3,8,lastfrac,ew);pred=np.argmin(S,1);acc=np.mean([true[i]==labels[j] for i,j in enumerate(pred)])
  res=[]
  for w in [.2,.3,.4]:
   Z=(1-w)*zr(S)+w*zr(St);pr=np.argmin(Z,1);res.append((float(np.mean([true[i]==labels[j] for i,j in enumerate(pr)])),w))
  print('lastfrac',lastfrac,'endweight',ew,'acc',acc,'combo',sorted(res,reverse=True)[:2],'sec',time.time()-t0,flush=True)
