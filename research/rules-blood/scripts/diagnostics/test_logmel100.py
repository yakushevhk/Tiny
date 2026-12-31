# Validation-only feature experiment: causal EMA-normalized log-mel rules versus compressed cepstra.
import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
from build_rule_artifacts import dba
from msc_features import MEL,HAM,FRAME_LEN,HOP,FFT_LEN,CEP,PREEMPH
from msc_features import frames_from_pcm
from build_rule_artifacts import readwav
from numba import njit,prange
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
def raw_mel(row):
 x=readwav(row['path'])
 if len(x)<FRAME_LEN:return np.zeros((0,26+2)),np.zeros((0,15))
 y=np.empty_like(x);y[0]=x[0];y[1:]=x[1:]-PREEMPH*x[:-1]
 nfr=1+(len(x)-FRAME_LEN)//HOP;idx=np.arange(nfr)[:,None]*HOP+np.arange(FRAME_LEN)[None,:]
 fy=y[idx];raw=x[idx];zc=np.mean(raw[:,1:]*raw[:,:-1]<0.0,axis=1);ms=np.mean(raw*raw,axis=1)+1e-15
 spec=np.abs(np.fft.rfft(fy*HAM[None,:],FFT_LEN,axis=1))**2
 le=np.log(np.maximum(spec@MEL.T,1e-12))
 f15=frames_from_pcm(x)
 return np.concatenate([le,np.log(ms)[:,None],zc[:,None]],1),f15
def trim_pair(le,f15):
 e=f15[:,CEP];ids=np.where(e>=e.max()+np.log(.005))[0];a=max(0,int(ids[0])-6);b=min(len(f15),int(ids[-1])+7)
 return le[a:b],f15[a:b]
def backward(f):
 out=np.zeros_like(f);out[1:]=f[1:]-f[:-1];return out
def norm_mean_scale(vals):
 pool=np.concatenate(vals,0);return pool.mean(0),pool.std(0)+1e-6
t0=time.time();raw=[];raw15=[]
for r in rows:
 a,b=raw_mel(r);a,b=trim_pair(a,b);raw.append(a);raw15.append(b)
# train pooled mel stats for causal EMA
train=[i for i,x in enumerate(rows) if x['split']=='train'];mean,scales=norm_mean_scale([raw[i][:,:26] for i in train])
def ema_mel(z,alpha=.05,avg=2):
 c=z[:,:26].astype(float).copy();m=mean.copy();out=np.empty_like(c)
 for i in range(len(c)):
  m=(1-alpha)*m+alpha*c[i];out[i]=(c[i]-m)/scales
 ee=z[:,26].astype(float);zc=z[:,27].astype(float);ee=(ee-ee.mean())/(ee.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
 ex=np.column_stack([ee,zc]);n=(len(out)//avg)*avg
 if avg>1:
  out=out[:n].reshape(n//avg,avg,26).mean(1);ex=ex[:n].reshape(n//avg,avg,2).mean(1)
 return out,ex
def make(z,kind):
 base,ex=ema_mel(z)
 if kind=='mel':f=base
 elif kind=='meldelta':f=np.concatenate([base,backward(base)],1)
 elif kind=='melez':f=np.concatenate([base,.5*ex[:,0:1],.5*ex[:,1:2]],1)
 elif kind=='meldeltaez':f=np.concatenate([base,backward(base),.5*ex[:,0:1],.5*ex[:,1:2]],1)
 elif kind=='melhalf':f=base[:,::2]
 return f
print('prepared',time.time()-t0,flush=True)
outs={}
for kind in ['mel','melhalf','meldelta','melez','meldeltaez']:
 feats=[make(z,kind) for z in raw]
 templates=[]
 for lab in sorted(set(x['label'] for x in rows)):
  ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab]
  templates.append({'label':lab,'frames':dba([feats[i] for i in ids],iters=4)})
 ev,labs,S=SM.evaluate(rows,feats,templates,'validation');acc=sum(x['correct'] for x in ev)/len(ev);top5=sum(x['true'] in [labs[j] for j in np.argsort(S[k])[:5]] for k,x in enumerate(ev))/len(ev)
 print(kind,acc,'top5',top5,'dim',feats[0].shape[1],'sec',time.time()-t0,flush=True);outs[kind]=(S,labs)
 np.savez(f'/tmp/msw100-{kind}-validation.npz',S=S,labs=np.array(labs),true=np.array([x['label'] for x in rows if x['split']=='validation']))
# combine best with teacher var matrix if exists
try:
 zt=np.load('/tmp/msw100-teacher-var-validation.npz',allow_pickle=True);St=zt['S'];true=[str(x) for x in zt['true']]
 for kind,(S,labs) in outs.items():
  res=[]
  for w in np.linspace(0,1,21):
   Zs=(S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9);Zt=(St-St.mean(1,keepdims=True))/(St.std(1,keepdims=True)+1e-9);Z=(1-w)*Zs+w*Zt
   pred=np.argmin(Z,1);acc=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);res.append((acc,w))
  print(kind,'combo',sorted(res,reverse=True)[:2],flush=True)
except Exception as e:print('combo skip',e)
