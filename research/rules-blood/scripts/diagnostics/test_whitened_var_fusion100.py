# Validation-only second-round feature experiment: regularized whitened mel, variance weighting, and cepstral fusion.
import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_causal_speech_rules as C
from build_rule_artifacts import dba,dtw_path
from msc_features import MEL,HAM,FRAME_LEN,HOP,FFT_LEN,CEP,PREEMPH,frames_from_pcm
from build_rule_artifacts import readwav
from numba import njit,prange
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
def raw_mel(row):
 x=readwav(row['path']);y=np.empty_like(x);y[0]=x[0];y[1:]=x[1:]-PREEMPH*x[:-1]
 nfr=1+(len(x)-FRAME_LEN)//HOP;idx=np.arange(nfr)[:,None]*HOP+np.arange(FRAME_LEN)[None,:]
 fy=y[idx];rawx=x[idx];zc=np.mean(rawx[:,1:]*rawx[:,:-1]<0.0,axis=1);ms=np.mean(rawx*rawx,axis=1)+1e-15
 spec=np.abs(np.fft.rfft(fy*HAM[None,:],FFT_LEN,axis=1))**2;le=np.log(np.maximum(spec@MEL.T,1e-12))
 f15=frames_from_pcm(x);e=f15[:,CEP];ids=np.where(e>=e.max()+np.log(.005))[0];a=max(0,int(ids[0])-6);b=min(len(f15),int(ids[-1])+7)
 return np.concatenate([le,np.log(ms)[:,None],zc[:,None]],1)[a:b],f15[a:b]
def backward(f):
 out=np.zeros_like(f);out[1:]=f[1:]-f[:-1];return out
t0=time.time();rr=[raw_mel(x) for x in rows];raw=[z[0] for z in rr];train=[i for i,x in enumerate(rows) if x['split']=='train']
pool=np.concatenate([raw[i][:,:26] for i in train],0);mean=pool.mean(0);scales=pool.std(0)+1e-6
def ema_mel(z,alpha=.05,avg=2):
 c=z[:,:26].astype(float).copy();m=mean.copy();out=np.empty_like(c)
 for i in range(len(c)):m=(1-alpha)*m+alpha*c[i];out[i]=(c[i]-m)/scales
 ee=z[:,26].astype(float);zc=z[:,27].astype(float);ee=(ee-ee.mean())/(ee.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
 ex=np.column_stack([ee,zc]);n=(len(out)//avg)*avg
 if avg>1:out=out[:n].reshape(n//avg,avg,26).mean(1);ex=ex[:n].reshape(n//avg,avg,2).mean(1)
 return out,ex
melbase=[ema_mel(z) for z in raw]
Xpool=np.concatenate([melbase[i][0] for i in train],0);cov=np.cov(Xpool,rowvar=False);evals,evecs=np.linalg.eigh(cov);order=np.argsort(evals)[::-1];evals=evals[order];evecs=evecs[:,order]
def white(frac):
 ev=np.maximum(evals,frac*evals[0]);return evecs@np.diag(1/np.sqrt(ev))@evecs.T
# cep ez baseline features
sa=json.load(open('/tmp/rules-msw100-train80-speech-ema.json'));cmean=np.array(sa['frontend_train_mean']);cscales=np.array(sa['frontend_train_scales'])
def cepfeat(i):
 z=rr[i][1];base=C.ema_transform(z,cmean,cscales,sa['frontend_ema_alpha'],2)
 ee=z[:,13].astype(float);zc=z[:,14].astype(float);ee=(ee-ee.mean())/(ee.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
 extra=np.column_stack([ee,zc]);n=(len(extra)//2)*2;extra=extra[:n].reshape(n//2,2,2).mean(1)
 L=len(base);extra=extra[:L]
 if len(extra)<L:extra=np.pad(extra,((0,L-len(extra)),(0,0)),mode='edge')
 return np.concatenate([base,.5*extra[:,0:1],.5*extra[:,1:2]],axis=1)
cep=[cepfeat(i) for i in range(len(rows))]
# lengths same by construction
print('prepared',time.time()-t0,flush=True)
def build_features(kind):
 if kind.startswith('wm'):
  W=white(float(kind[2:]));return [np.concatenate([b@W,.5*ex[:,0:1],.5*ex[:,1:2]],1) for b,ex in melbase]
 if kind.startswith('fuse'):
  # equal-scale concat after whitening; cep already lifter-scaled
  frac=float(kind[4:]);W=white(frac);return [np.concatenate([c,(b@W)*0.7,.35*ex[:,0:1],.35*ex[:,1:2]],1) for c,(b,ex) in zip(cep,melbase)]
def packfixed(xs,maxlen=180):
 lens=np.array([min(len(x),maxlen) for x in xs]);m=max(lens);d=xs[0].shape[1];arr=np.zeros((len(xs),m,d))
 for i,x in enumerate(xs):arr[i,:len(x)]=x[:len(x)]
 return arr,lens
@njit(cache=True)
def dtw_weighted_one(a,b,var,floor):
 n=len(a);m=len(b);d=a.shape[1];inf=1e100;cost=np.full((n+1,m+1),inf);cost[0,0]=0.0
 for i in range(1,n+1):
  for j in range(1,m+1):
   c=0.0
   for k in range(d):
    z=a[i-1,k]-b[j-1,k];c+=z*z/(var[j-1,k]+floor)
   c/=d
   best=cost[i-1,j]
   if cost[i,j-1]<best:best=cost[i,j-1]
   if cost[i-1,j-1]<best:best=cost[i-1,j-1]
   cost[i,j]=best+c
 return cost[n,m]/(n+m)
@njit(parallel=True,cache=True)
def eval_weighted(feats_arr,feats_lens,temps_arr,temps_lens,vars_arr,floor):
 n=len(feats_lens);nt=len(temps_lens);out=np.empty((n,nt))
 for ii in prange(n):
  fl=feats_lens[ii];a=feats_arr[ii,:fl]
  for j in range(nt):
   tl=temps_lens[j];out[ii,j]=dtw_weighted_one(a,temps_arr[j,:tl],vars_arr[j,:tl],floor)
 return out
def evaluate_feat(feats,floor):
 templates=[]
 for lab in sorted(set(x['label'] for x in rows)):
  ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab]
  templates.append({'label':lab,'frames':dba([feats[i] for i in ids],iters=4)})
 vars=[]
 for tem in templates:
  ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==tem['label']]
  cen=tem['frames'];acc=np.zeros_like(cen);cnt=np.zeros(len(cen))+1e-9
  for i in ids:
   pi,pj,_=dtw_path(feats[i],cen)
   for a,b in zip(pi,pj):acc[b]+=(feats[i][a]-cen[b])**2;cnt[b]+=1
  vars.append(acc/cnt[:,None])
 validx=[i for i,x in enumerate(rows) if x['split']=='validation'];X,Xl=packfixed([feats[i] for i in validx]);T,Tl=packfixed([x['frames'] for x in templates]);V,Vl=packfixed(vars)
 S=eval_weighted(X,Xl,T,Tl,V,floor);labs=[x['label'] for x in templates];true=[rows[i]['label'] for i in validx];pred=np.argmin(S,1);acc=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);top5=sum(true[i] in [labs[x] for x in np.argsort(S[i])[:5]] for i in range(len(true)))/len(true)
 return acc,top5,S,labs,true
outs={}
for kind in ['wm0.01','wm0.03','fuse0.01','fuse0.03']:
 feats=build_features(kind)
 for vf in [1e9,.7,.3]:
  acc,top5,S,labs,true=evaluate_feat(feats,vf);outs[(kind,vf)]=(S,labs,true)
  print(kind,'vf',vf,'acc',acc,'top5',top5,'sec',time.time()-t0,flush=True)
  np.savez(f'/tmp/msw100-{kind}-var{vf}-validation.npz',S=S,labs=np.array(labs),true=np.array(true))
# combine best two/three existing matrices by row-z grid coarse
zt=np.load('/tmp/msw100-teacher-compvar-validation.npz',allow_pickle=True) if __import__('os').path.exists('/tmp/msw100-teacher-compvar-validation.npz') else np.load('/tmp/msw100-teacher-var-validation.npz',allow_pickle=True)
St=zt['S']
zs=np.load('/tmp/msw100-speech-var-ez-validation.npz',allow_pickle=True);Sc=zs['S']
# use best feature by accuracy
key=max(outs,key=lambda k:sum(np.array(outs[k][2])==np.array(outs[k][1])[np.argmin(outs[k][0],1)])/len(outs[k][2]))
Sm,labs,true=outs[key]
print('best feature key',key)
res=[]
for ws in np.linspace(0,.8,9):
 for wt in np.linspace(0,.8,9):
  wm=1-ws-wt
  if wm<0:continue
  def rz(S):return (S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9)
  Z=ws*rz(Sc)+wt*rz(St)+wm*rz(Sm);pred=np.argmin(Z,1);acc=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);top5=sum(true[i] in [labs[x] for x in np.argsort(Z[i])[:5]] for i in range(len(true)))/len(true);res.append((acc,top5,ws,wt,wm))
print('three way best',sorted(res,reverse=True)[:8],flush=True)
