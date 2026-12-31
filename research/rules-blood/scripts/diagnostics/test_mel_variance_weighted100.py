# Validation-only experiment: variance-weighted DTW over causal explicit log-mel/whitened-mel features.
# Tests whether richer non-neural spectral detail, rather than a neural bridge, is the missing acoustic information.
import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
from build_rule_artifacts import dba,dtw_path,readwav
from msc_features import MEL,HAM,FRAME_LEN,HOP,FFT_LEN,CEP,PREEMPH
import build_hybrid_msw100_variance_rules as HB
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
def raw_mel(row):
 x=readwav(row['path']);y=np.empty_like(x);y[0]=x[0];y[1:]=x[1:]-PREEMPH*x[:-1]
 nfr=1+(len(x)-FRAME_LEN)//HOP;idx=np.arange(nfr)[:,None]*HOP+np.arange(FRAME_LEN)[None,:]
 fy=y[idx];rawx=x[idx];zc=np.mean(rawx[:,1:]*rawx[:,:-1]<0.0,axis=1);ms=np.mean(rawx*rawx,axis=1)+1e-15
 spec=np.abs(np.fft.rfft(fy*HAM[None,:],FFT_LEN,axis=1))**2;le=np.log(np.maximum(spec@MEL.T,1e-12))
 from msc_features import frames_from_pcm
 f15=frames_from_pcm(x);e=f15[:,CEP];ids=np.where(e>=e.max()+np.log(.005))[0];a=max(0,int(ids[0])-6);b=min(len(f15),int(ids[-1])+7)
 return np.concatenate([le,np.log(ms)[:,None],zc[:,None]],1)[a:b]
def ema(z,mean,scales,alpha=.05,avg=2):
 c=z[:,:26].astype(float).copy();m=mean.copy();out=np.empty_like(c)
 for i in range(len(c)):m=(1-alpha)*m+alpha*c[i];out[i]=(c[i]-m)/scales
 ee=z[:,26].astype(float);zc=z[:,27].astype(float);n=(len(out)//avg)*avg
 if avg>1:out=out[:n].reshape(n//avg,avg,26).mean(1);ee=ee[:n].reshape(n//avg,avg).mean(1);zc=zc[:n].reshape(n//avg,avg).mean(1)
 ee=(ee-ee.mean())/(ee.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
 return np.column_stack([out,.5*ee,.5*zc])
def backward13(f,nbase):
 d=np.zeros((len(f),nbase));d[1:]=f[1:,:nbase]-f[:-1,:nbase];return np.concatenate([f,d],1)
def packfixed(xs,maxlen):return HB.packfixed(xs,maxlen)
def template_variance(feats,ids,center):return HB.template_variance(feats,ids,center)
t0=time.time();raw=[raw_mel(x) for x in rows];train=[i for i,x in enumerate(rows) if x['split']=='train']
pool=np.concatenate([raw[i][:,:26] for i in train],0);mean=pool.mean(0);scales=pool.std(0)+1e-6
base=[ema(z,mean,scales) for z in raw];Xcov=np.concatenate([base[i][:,:26] for i in train],0);cov=np.cov(Xcov,rowvar=False);evals,evecs=np.linalg.eigh(cov);order=np.argsort(evals)[::-1];evals=evals[order];evecs=evecs[:,order]
print('prepared','sec',time.time()-t0,'eigmax',evals[0],flush=True)
def transform(kind):
 if kind=='diag':return np.eye(26)
 frac=float(kind[5:]);ev=np.maximum(evals,frac*evals[0]);return evecs@np.diag(1/np.sqrt(ev))@evecs.T
labels=sorted(set(x['label'] for x in rows));validx=[i for i,x in enumerate(rows) if x['split']=='validation'];true=[rows[i]['label'] for i in validx]
zt=np.load('/tmp/msw100-teacher-var-validation.npz',allow_pickle=True);St=zt['S']
results={}
for kind in ['diag','white0.1','white0.03','white0.01']:
 W=transform(kind);basef=[]
 for f in base:basef.append(np.concatenate([f[:,:26]@W.T,f[:,26:]],1))
 for delta in [False,True]:
  feats=[backward13(f,26) if delta else f for f in basef]
  templates=[];vars_=[]
  for lab in labels:
   ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab]
   cen=dba([feats[i] for i in ids],iters=4);var=template_variance(feats,ids,cen);templates.append(cen);vars_.append(var)
  T,Tl=packfixed(templates,120);V,_=packfixed(vars_,120);X,Xl=packfixed([feats[i] for i in validx],120)
  for floor in [.1,.3,.7]:
   S=HB.eval_weighted(X,Xl,T,Tl,V,floor,8)
   pred=np.argmin(S,1)
   acc=sum(true[ii]==labels[jj] for ii,jj in enumerate(pred))/len(true)
   top5=sum(true[ii] in [labels[x] for x in np.argsort(S[ii])[:5]] for ii in range(len(true)))/len(true)
   res=[]
   Zs=(S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9);Zt=(St-St.mean(1,keepdims=True))/(St.std(1,keepdims=True)+1e-9)
   for w in np.linspace(0,1,21):
    Z=(1-w)*Zs+w*Zt;pr=np.argmin(Z,1);res.append((sum(true[i]==labels[j] for i,j in enumerate(pr))/len(true),float(w)))
   print(kind,'delta',delta,'floor',floor,'acc',acc,'top5',top5,'combo',sorted(res,reverse=True)[:2],'dim',feats[0].shape[1],'sec',time.time()-t0,flush=True)
   results[(kind,delta,floor)]=(acc,top5)
