# Validation-only explicit DSP experiment: LPC/formant trajectories added to causal cepstral DTW.
# Formants are classical deterministic acoustic measurements, not neural inference.
import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_causal_speech_rules as C
import importlib.util
from build_rule_artifacts import dba,readwav
from msc_features import frames_from_pcm,CEP,FRAME_LEN,HOP,HAM,PREEMPH
from numba import njit,prange
spec=importlib.util.spec_from_file_location('HB','/home/ubuntu/repos/Tiny/research/rules-blood/scripts/build_hybrid_msw100_variance_rules.py');HB=importlib.util.module_from_spec(spec);spec.loader.exec_module(HB)
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
@njit(cache=True)
def levinson(r,order):
 a=np.zeros(order+1);a[0]=1.0;e=r[0]+1e-12
 for i in range(1,order+1):
  acc=r[i]
  for j in range(1,i):acc+=a[j]*r[i-j]
  k=-acc/e
  anew=np.zeros(order+1);anew[0]=1.0
  for j in range(1,i):anew[j]=a[j]+k*a[i-j]
  anew[i]=k
  for j in range(order+1):a[j]=anew[j]
  e*=max(1e-8,1.0-k*k)
 return a
@njit(parallel=True,cache=True)
def lpc_all(frames,order):
 n=len(frames);fl=len(frames[0]);out=np.empty((n,order+1))
 for q in prange(n):
  x=frames[q];r=np.zeros(order+1)
  for lag in range(order+1):
   s=0.0
   for i in range(lag,fl):s+=x[i]*x[i-lag]
   r[lag]=s
  out[q]=levinson(r,order)
 return out
def trim_indices(x):
 f=frames_from_pcm(x);e=f[:,CEP];ids=np.where(e>=e.max()+np.log(.005))[0];a=max(0,int(ids[0])-6);b=min(len(f),int(ids[-1])+7)
 return f,a,b
def formants_row(row,order=10):
 x=readwav(row['path']);f,a,b=trim_indices(x);y=np.empty_like(x);y[0]=x[0];y[1:]=x[1:]-PREEMPH*x[:-1]
 nfr=1+(len(x)-FRAME_LEN)//HOP;idx=np.arange(nfr)[:,None]*HOP+np.arange(FRAME_LEN)[None,:];fr=y[idx]*HAM[None,:]
 aa=lpc_all(fr,order);out=[]
 for coef in aa:
  roots=np.roots(coef);roots=roots[(roots.imag>1e-6)&(np.abs(roots)<1.0)]
  if len(roots)==0:out.append([0.0]*6);continue
  ang=np.arctan2(roots.imag,roots.real);freq=ang*16000/(2*np.pi);bw=-0.5*np.log(np.abs(roots))*16000/np.pi
  ok=(freq>120)&(freq<4800)&(bw<1200);freq=freq[ok];bw=bw[ok]
  ix=np.argsort(freq)[:3];freq=np.sort(freq[ix]) if len(ix) else []
  vals=[0.0]*6
  for q,frq in enumerate(freq):
   vals[q]=np.log(frq/1000.0)
  vals[3]=min(len(freq),3)/3.0
  # simple spectral root compactness/stability scalars
  vals[4]=float(np.mean(np.abs(roots))) if len(roots) else 0.0;vals[5]=float(np.std(freq)/1000.0) if len(freq)>1 else 0.0
  out.append(vals)
 z=np.array(out)[a:b];n=(len(z)//2)*2
 if n==0:return z
 return z[:n].reshape(n//2,2,6).mean(1)
t0=time.time();print('start',flush=True)
form=[formants_row(x) for x in rows]
print('formants done',len(form),'sec',time.time()-t0,flush=True)
mean,scales=C.pooled_stats(rows);base=[HB.speech_feature(x,mean,scales,.05) for x in rows]
# normalize formant dimensions on train, robustly downweight unstable scalar dimensions
pool=np.concatenate([form[i] for i,x in enumerate(rows) if x['split']=='train'],0);fm=pool.mean(0);fs=pool.std(0)+1e-6
labels=sorted(set(x['label'] for x in rows));validx=[i for i,x in enumerate(rows) if x['split']=='validation'];true=[rows[i]['label'] for i in validx]
zt=np.load('/tmp/msw100-teacher-var-validation.npz',allow_pickle=True);St=zt['S']
for scale in [.25,.5,1.0]:
 for fdelta in [False,True]:
  feats=[]
  for i,f in enumerate(base):
   ff=(form[i]-fm)/fs;ff[:,3:]*=.5;ff*=scale
   if fdelta:
    d=np.zeros_like(ff);d[1:]=ff[1:]-ff[:-1];ff=np.concatenate([ff,d],1)
   n=min(len(f),len(ff));feats.append(np.concatenate([f[:n],ff[:n]],1))
  templates=[]
  for lab in labels:
   ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab];templates.append({'label':lab,'frames':dba([feats[i] for i in ids],iters=4)})
  ev,labs,S=SM.evaluate(rows,feats,templates,'validation');acc=sum(x['correct'] for x in ev)/len(ev);top5=sum(x['true'] in [labs[j] for j in np.argsort(S[k])[:5]] for k,x in enumerate(ev))/len(ev)
  res=[];Zs=(S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9);Zt=(St-St.mean(1,keepdims=True))/(St.std(1,keepdims=True)+1e-9)
  for w in np.linspace(0,1,21):
   Z=(1-w)*Zs+w*Zt;pred=np.argmin(Z,1);res.append((sum(ev[i]['true']==labs[j] for i,j in enumerate(pred))/len(ev),float(w)))
  print('scale',scale,'fdelta',fdelta,'acc',acc,'top5',top5,'combo',sorted(res,reverse=True)[:2],'dim',feats[0].shape[1],'sec',time.time()-t0,flush=True)
