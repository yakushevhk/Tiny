# Validation-only experiment: fixed train-derived linear whitening/PCA of causal log-mel features.
# The transform is explicit linear DSP statistics, not neural inference.
import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
from build_rule_artifacts import dba
from msc_features import MEL,HAM,FRAME_LEN,HOP,FFT_LEN,CEP,PREEMPH,frames_from_pcm
from build_rule_artifacts import readwav
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
def raw_mel(row):
 x=readwav(row['path']);y=np.empty_like(x);y[0]=x[0];y[1:]=x[1:]-PREEMPH*x[:-1]
 nfr=1+(len(x)-FRAME_LEN)//HOP;idx=np.arange(nfr)[:,None]*HOP+np.arange(FRAME_LEN)[None,:]
 fy=y[idx];rawx=x[idx];zc=np.mean(rawx[:,1:]*rawx[:,:-1]<0.0,axis=1);ms=np.mean(rawx*rawx,axis=1)+1e-15
 spec=np.abs(np.fft.rfft(fy*HAM[None,:],FFT_LEN,axis=1))**2;le=np.log(np.maximum(spec@MEL.T,1e-12))
 f15=frames_from_pcm(x);e=f15[:,CEP];ids=np.where(e>=e.max()+np.log(.005))[0];a=max(0,int(ids[0])-6);b=min(len(f15),int(ids[-1])+7)
 return np.concatenate([le,np.log(ms)[:,None],zc[:,None]],1)[a:b]
def backward(f):
 out=np.zeros_like(f);out[1:]=f[1:]-f[:-1];return out
t0=time.time();raw=[raw_mel(x) for x in rows];train=[i for i,x in enumerate(rows) if x['split']=='train']
pool=np.concatenate([raw[i][:,:26] for i in train],0);mean=pool.mean(0);scales=pool.std(0)+1e-6
def ema(z,alpha=.05,avg=2):
 c=z[:,:26].astype(float).copy();m=mean.copy();out=np.empty_like(c)
 for i in range(len(c)):m=(1-alpha)*m+alpha*c[i];out[i]=(c[i]-m)/scales
 ee=z[:,26].astype(float);zc=z[:,27].astype(float);ee=(ee-ee.mean())/(ee.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
 ex=np.column_stack([ee,zc]);n=(len(out)//avg)*avg
 if avg>1:out=out[:n].reshape(n//avg,avg,26).mean(1);ex=ex[:n].reshape(n//avg,avg,2).mean(1)
 return out,ex
base=[ema(z) for z in raw]
# covariance on causal-normalized train mel frames
X=np.concatenate([base[i][0] for i in train],0);cov=np.cov(X,rowvar=False)
evals,evecs=np.linalg.eigh(cov);order=np.argsort(evals)[::-1];evals=evals[order];evecs=evecs[:,order]
print('prepared cov eig',evals[:5],evals[-3:],'sec',time.time()-t0,flush=True)
def transform(kind):
 if kind=='diag':return np.eye(26)
 if kind.startswith('white'):
  # eigenvalue floor relative to largest; whitening amplifies stable directions but regularizes tiny ones
  frac=float(kind[5:]);ev=np.maximum(evals,frac*evals[0]);return evecs@np.diag(1/np.sqrt(ev))@evecs.T
 if kind.startswith('pca'):
  k=int(kind[3:]);return evecs[:,:k].T
outs={}
for kind in ['diag','white1.0','white0.1','white0.03','white0.01','pca20','pca13']:
 W=transform(kind);feats=[]
 for z,(b,ex) in zip(raw,base):
  bb=b@W.T if W.shape[0]==26 and W.shape[1]==26 else b@W.T
  # shapes: pca W kx26, same multiplication works
  f=np.concatenate([bb,.5*ex[:,0:1],.5*ex[:,1:2]],1)
  feats.append(f)
 templates=[]
 for lab in sorted(set(x['label'] for x in rows)):
  ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab]
  templates.append({'label':lab,'frames':dba([feats[i] for i in ids],iters=4)})
 ev,labs,S=SM.evaluate(rows,feats,templates,'validation');acc=sum(x['correct'] for x in ev)/len(ev);top5=sum(x['true'] in [labs[j] for j in np.argsort(S[k])[:5]] for k,x in enumerate(ev))/len(ev)
 print(kind,acc,'top5',top5,'dim',feats[0].shape[1],'sec',time.time()-t0,flush=True);outs[kind]=(S,labs)
# combos with teacher var
zt=np.load('/tmp/msw100-teacher-var-validation.npz',allow_pickle=True);St=zt['S'];true=[str(x) for x in zt['true']]
for kind,(S,labs) in outs.items():
 res=[]
 for w in np.linspace(0,1,21):
  Zs=(S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9);Zt=(St-St.mean(1,keepdims=True))/(St.std(1,keepdims=True)+1e-9);Z=(1-w)*Zs+w*Zt
  pred=np.argmin(Z,1);acc=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);res.append((acc,w))
 print(kind,'combo',sorted(res,reverse=True)[:2],flush=True)
