# Validation-safe explicit metric extraction: learn global nonnegative DTW dimension weights
# on TRAIN rows only, using cost contributions along baseline DTW paths, then evaluate exact weighted DTW on validation.
# This is an offline interpretable linear metric rule, not hidden inference.
import sys,pickle,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import importlib.util
from numba import njit,prange
from scipy.optimize import minimize
spec=importlib.util.spec_from_file_location('HB','/home/ubuntu/repos/Tiny/research/rules-blood/scripts/build_hybrid_msw100_variance_rules.py');HB=importlib.util.module_from_spec(spec);spec.loader.exec_module(HB)
@njit(cache=True)
def contrib_one(a,b,var,floor,band,out):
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
 i=n;j=m;steps=0
 while i>0 and j>0:
  for k in range(d):
   z=a[i-1,k]-b[j-1,k];out[k]+=z*z/(var[j-1,k]+floor)
  steps+=1;pm=parent[i,j]
  if pm==1:i-=1
  elif pm==2:j-=1
  else:i-=1;j-=1
 for k in range(d):out[k]/=(d*(n+m))
 return cost[n,m]/(n+m)
@njit(parallel=True,cache=True)
def all_contrib(X,Xl,T,Tl,V,floor,band):
 out=np.zeros((len(Xl),len(Tl),X.shape[2]),dtype=np.float32);base=np.empty((len(Xl),len(Tl)),dtype=np.float32)
 for ii in prange(len(Xl)):
  a=X[ii,:Xl[ii]]
  for j in range(len(Tl)):
   o=np.zeros(X.shape[2]);base[ii,j]=contrib_one(a,T[j,:Tl[j]],V[j,:Tl[j]],floor,band,o);out[ii,j]=o
 return base,out
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');feats=pickle.load(open('/tmp/msw100-alltrain-speech-feats.pkl','rb'))
art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-hybrid-variance.json'))
speech=art['templates'];labs=[x['label'] for x in speech];Tarr=[np.array(x['frames'],dtype=np.float64) for x in speech];Varr=[np.array(x['variance'],dtype=np.float64) for x in speech]
true=np.array([x['label'] for x in rows]);trix=np.array([x['label'] for x in rows]);labix=np.array([labs.index(x) for x in true])
tridx=np.array([i for i,x in enumerate(rows) if x['split']=='train']);vaidx=np.array([i for i,x in enumerate(rows) if x['split']=='validation'])
t0=time.time();Xtr,Ltr=HB.packfixed([feats[i] for i in tridx],120);Xva,Lva=HB.packfixed([feats[i] for i in vaidx],120);T,TL=HB.packfixed(Tarr,120);V,_=HB.packfixed(Varr,120)
print('packed',Xtr.shape,T.shape,'sec',time.time()-t0,flush=True)
baseTr,Ctr=all_contrib(Xtr,Ltr,T,TL,V,.3,8);print('contrib train',baseTr.shape,Ctr.shape,'baseacc',np.mean(np.argmin(baseTr,1)==labix[tridx]),'sec',time.time()-t0,flush=True)
# train-only stratified subsample for optimization speed, all speakers represented randomly but fixed
rng=np.random.RandomState(0);sel=[]
for lab in labs:
 ids=np.where((true[tridx]==lab))[0];sel.extend(rng.choice(ids,min(40,len(ids)),replace=False))
sel=np.array(sel);Cc=Ctr[sel];yy=labix[tridx][sel];d=Cc.shape[2];temp=20.0
def objgrad(logw):
 w=np.exp(logw);scores=np.tensordot(Cc,w,axes=([2],[0]));corr=scores[np.arange(len(yy)),yy];diff=temp*(corr[:,None]-scores)
 # CE loss log(1+sum wrong exp); exclude correct by very negative at correct
 diff[np.arange(len(yy)),yy]=-1e30;mx=diff.max(1);p=np.exp(diff-mx[:,None]);den=p.sum(1);loss=np.mean(mx+np.log(den))+.03*np.sum(logw*logw)
 prob=p/den[:,None];prob[np.arange(len(yy)),yy]=0
 # dloss/dw_k = temp*(correct cost - expected incorrect cost)
 avgexp=np.tensordot(prob,Cc,axes=([0,1],[0,1]))/len(yy);avgcorr=Cc[np.arange(len(yy)),yy].mean(0)
 gd=temp*(avgcorr-avgexp)+.06*logw
 # chain through logw
 return float(loss),gd*w
res=minimize(objgrad,np.zeros(d),jac=True,method='L-BFGS-B',options={'maxiter':200,'ftol':1e-7,'maxls':30})
w=np.exp(res.x);print('opt',res.fun,res.nit,'weights',np.round(w,3).tolist(),'sec',time.time()-t0,flush=True)
# exact eval weighted by multiplying feature dims sqrt(w) and variance unchanged; use validation only
Xva2=Xva*np.sqrt(w)[None,None,:];T2=T*np.sqrt(w)[None,None,:]
for wwname,XX,TT in [('learned',Xva2,T2),('base',Xva,T)]:
 S=HB.eval_weighted(XX,Lva,TT,TL,V,.3,8);pred=np.argmin(S,1);acc=np.mean(pred==labix[vaidx]);top5=np.mean([labix[vaidx][i] in np.argsort(S[i])[:5] for i in range(len(vaidx))])
 print(wwname,'validation acc',acc,'top5',top5,'sec',time.time()-t0,flush=True)
np.savez('/tmp/msw100-learned-dtw-metric.npz',weights=w,Ctr=Ctr[:100],baseTr=baseTr[:100],optimizer_x=res.x)
