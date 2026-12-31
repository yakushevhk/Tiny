# Runtime-shaped explicit algebraic bridge diagnostic: quadratic polynomial DSP→pseudo-hidden PCA32,
# then classification by explicit prototypes/DTW rather than a trained sequence classifier.
import sys,json,numpy as np,time,os
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_teacher_rules as TM
from build_rule_artifacts import readwav,dba
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from numba import njit,prange
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
def loadone(splitdir,x,offset=-22.0,ctx=10):
 fp=f'{splitdir}/{x["id"]}.final.json';hp=f'{splitdir}/{x["id"]}-encoder_output.f32bin'
 if not os.path.exists(fp) or not os.path.exists(hp):return None
 meta=json.load(open(fp));H=np.fromfile(hp,dtype=np.float32).reshape((-1,512));ev=[e for e in meta.get('forced_events',[]) if not e.get('blank')]
 aa=max(0,min(int(e['frame']) for e in ev)-1) if ev else 0;bb=min(len(H),max(int(e['frame'])+max(1,int(e.get('duration',1))) for e in ev)+2) if ev else len(H)
 base,a,btrim=TM.uv_detail_loose_energy(readwav(x['path']));X=[];hh=[]
 for q in range(aa,bb):
  c=int(round(q*4+offset-a))
  padded=np.pad(base,((ctx,ctx),(0,0)),mode='edge')
  cc=max(0,min(len(base)-1,c))+ctx
  X.append(padded[cc-ctx:cc+ctx+1].reshape(-1));hh.append(H[q])
 if len(X)<3:return None
 return {'label':x['label'],'X':np.array(X),'H':np.array(hh)}
def collect(rr,sd):
 out=[]
 for x in rr:
  z=loadone(sd,x)
  if z is not None:out.append(z)
 return out
@njit(cache=True)
def dtw(a,b):
 n=len(a);m=len(b);cost=np.full((n+1,m+1),1e100);cost[0,0]=0.0
 for i in range(1,n+1):
  for j in range(1,m+1):
   d=a[i-1]-b[j-1];c=np.dot(d,d)/len(d);best=cost[i-1,j]
   if cost[i,j-1]<best:best=cost[i,j-1]
   if cost[i-1,j-1]<best:best=cost[i-1,j-1]
   cost[i,j]=best+c
 return cost[n,m]/(n+m)
@njit(parallel=True,cache=True)
def evaldtw(X,Xl,T,Tl):
 out=np.empty((len(Xl),len(Tl)))
 for ii in prange(len(Xl)):
  for j in range(len(Tl)):out[ii,j]=dtw(X[ii,:Xl[ii]],T[j,:Tl[j]])
 return out
def pack(xs):
 lens=np.array([len(x) for x in xs]);m=max(lens);d=xs[0].shape[1];arr=np.zeros((len(xs),m,d))
 for i,x in enumerate(xs):arr[i,:len(x)]=x
 return arr,lens
t0=time.time();train=[x for x in rows if x['split']=='train'];val=[x for x in rows if x['split']=='validation']
cache='/tmp/msw100-hidden-bridge-edge-cache.pkl'
if os.path.exists(cache):
 import pickle;tr,va=pickle.load(open(cache,'rb'))
else:
 tr=collect(train,'/tmp/msw-teacher-traces-msw100-train80-activations/beam1/train80');va=collect(val,'/tmp/msw-teacher-traces-msw100-validation-activations/beam1/validation0')
 import pickle;pickle.dump((tr,va),open(cache,'wb'))
Xtr=np.concatenate([z['X'] for z in tr]);Htr=np.concatenate([z['H'] for z in tr]);xs=StandardScaler().fit(Xtr);hs=StandardScaler().fit(Htr);pca=PCA(n_components=32,random_state=0).fit(hs.transform(Htr));xpca=PCA(n_components=32,random_state=0).fit(xs.transform(Xtr));poly=PolynomialFeatures(degree=2,include_bias=False)
Ltr=xs.transform(Xtr);Qtr=poly.fit_transform(xpca.transform(Ltr));Ptr=pca.transform(hs.transform(Htr));rg=Ridge(alpha=10).fit(Qtr,Ptr)
print('fitted rows',len(tr),len(va),'sec',time.time()-t0,flush=True)
def pseq(z):return rg.predict(poly.transform(xpca.transform(xs.transform(z['X'])))).astype(np.float32)
def tseq(z):return pca.transform(hs.transform(z['H'])).astype(np.float32)
labs=sorted(set(x['label'] for x in rows));true=np.array([z['label'] for z in va]);labix=np.array([labs.index(x) for x in true])
for name,seqfun in [('quadratic-pseudo',pseq),('true-pca-oracle',tseq)]:
 seqs=[seqfun(z) for z in tr];vseq=[seqfun(z) for z in va];templates=[]
 for lab in labs:
  rr=[x for x,z in zip(seqs,tr) if z['label']==lab]
  templates.append(dba(rr,iters=3) if rr else np.zeros((3,32),dtype=np.float32))
 X,L=pack(vseq);T,TL=pack(templates);S=evaldtw(X,L,T,TL);pred=np.argmin(S,1);acc=np.mean(pred==labix);top5=np.mean([labix[i] in np.argsort(S[i])[:5] for i in range(len(S))]);np.savez('/tmp/msw100-'+name+'-dba-validation.npz',S=S,labs=np.array(labs),true=true)
 print(name,'dtw validation',acc,'top5',top5,'sec',time.time()-t0,flush=True)
# nearest mean-template control without DBA iterations
for name,seqfun in [('quadratic-pseudo',pseq),('true-pca-oracle',tseq)]:
 seqs=[seqfun(z) for z in tr];vseq=[seqfun(z) for z in va];templates=[]
 for lab in labs:
  rr=[x for x,z in zip(seqs,tr) if z['label']==lab]
  if not rr:templates.append(np.zeros((3,32),dtype=np.float32));continue
  ln=int(np.median([len(x) for x in rr]));rs=[]
  for f in rr:
   pos=np.linspace(0,len(f)-1,ln);lo=np.floor(pos).astype(int);hi=np.minimum(lo+1,len(f)-1);tt=(pos-lo)[:,None];rs.append(f[lo]*(1-tt)+f[hi]*tt)
  templates.append(np.mean(rs,0))
 X,L=pack(vseq);T,TL=pack(templates);S=evaldtw(X,L,T,TL);np.savez('/tmp/msw100-'+name+'-meanproto-validation.npz',S=S,labs=np.array(labs),true=true)
 print(name,'meanproto dtw validation',np.mean(np.argmin(S,1)==labix),'sec',time.time()-t0,flush=True)
