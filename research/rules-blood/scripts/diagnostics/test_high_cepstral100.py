# Validation-only high-resolution cepstral frontend ablation: whether MFCC compression loses critical Russian phonetic detail.
import sys,numpy as np,time,pickle,os
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_causal_speech_rules as C
import importlib.util
from build_rule_artifacts import readwav,dba
from msc_features import frames_from_pcm,melhz,hzmel,BANDS,FRAME_LEN,HOP,FFT_LEN,HAM,MEL,CEP
spec=importlib.util.spec_from_file_location('HB','/home/ubuntu/repos/Tiny/research/rules-blood/scripts/build_hybrid_msw100_variance_rules.py');HB=importlib.util.module_from_spec(spec);spec.loader.exec_module(HB)
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl');cache='/tmp/msw100-train80-rawlogmel.pkl'
# cache trimmed log-mel/energy/zcr once; cepstra for arbitrary count are deterministic transforms of same log-mel matrix
if os.path.exists(cache):raw=pickle.load(open(cache,'rb'))
else:
 import numpy as np
 raw=[];ii=np.arange(BANDS)
 for x in rows:
  # reimplement frame extraction but retain logmel; use same trim energy as msc frontend
  pcm=readwav(x['path']);pcm=np.asarray(pcm,dtype=np.float64);y=np.empty_like(pcm);y[0]=pcm[0];y[1:]=pcm[1:]-.97*pcm[:-1]
  nfr=1+(len(pcm)-FRAME_LEN)//HOP;idx=np.arange(nfr)[:,None]*HOP+np.arange(FRAME_LEN)[None,:];fy=y[idx];rr=pcm[idx]
  zc=np.mean(rr[:,1:]*rr[:,:-1]<0,axis=1);ms=np.mean(rr*rr,axis=1)+1e-15;spec=np.abs(np.fft.rfft(fy*HAM[None,:],FFT_LEN,axis=1))**2;le=np.log(np.maximum(spec@MEL.T,1e-12));en=np.log(ms)
  ids=np.where(en>=en.max()+np.log(.005))[0];a=max(0,int(ids[0])-6);b=min(len(le),int(ids[-1])+7)
  raw.append((le[a:b].astype(np.float32),en[a:b].astype(np.float32),zc[a:b].astype(np.float32)))
 pickle.dump(raw,open(cache,'wb'))
print('raw ready',len(raw),flush=True)
def dctmat(n):return np.cos(np.pi/BANDS*(np.arange(BANDS)[None,:]+.5)*np.arange(n)[:,None])
def makefeat(info,n,alpha,mean,scales,W):
 le,ee,zc=info;D=dctmat(n);c=(le@D.T).astype(float);m=mean[:n].copy();base=np.empty_like(c)
 for i in range(len(c)):
  m=(1-alpha)*m+alpha*c[i];base[i]=(c[i]-m)/scales[:n]
 base*=W
 nn=(len(base)//2)*2;base=base[:nn].reshape(nn//2,2,n).mean(1);e2=ee[:nn].reshape(nn//2,2).mean(1);z2=zc[:nn].reshape(nn//2,2).mean(1)
 e2=(e2-e2.mean())/(e2.std()+1e-6);z2=(z2-z2.mean())/(z2.std()+1e-6);out=np.concatenate([base,.5*e2[:,None],.5*z2[:,None]],1);d=np.zeros_like(out[:,:n]);d[1:]=out[1:,:n]-out[:-1,:n]
 return np.concatenate([out,d],1)
validx=[i for i,x in enumerate(rows) if x['split']=='validation'];true=np.array([rows[i]['label'] for i in validx]);labs=sorted(set(x['label'] for x in rows));labix=np.array([labs.index(x) for x in true]);t0=time.time()
for n in [13,18,26]:
 D=dctmat(n);trainframes=np.concatenate([(raw[i][0]@D.T) for i,x in enumerate(rows) if x['split']=='train'],0);mean=trainframes.mean(0);scales=trainframes.std(0)+1e-6
 for hi in [.55,1.0]:
  W=np.array([1.0]*5+[hi]*(n-5));feats=[makefeat(raw[i],n,.05,mean,scales,W) for i in range(len(rows))];templates=[];vars=[]
  for lab in labs:
   ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab];cen=dba([feats[i] for i in ids],iters=4);templates.append({'label':lab,'frames':cen});vars.append(HB.template_variance(feats,ids,cen))
  X,L=HB.packfixed([feats[i] for i in validx],120);T,TL=HB.packfixed([x['frames'] for x in templates],120);V,_=HB.packfixed(vars,120);S=HB.eval_weighted(X,L,T,TL,V,.3,8);acc=np.mean(np.argmin(S,1)==labix);top5=np.mean([labix[i] in np.argsort(S[i])[:5] for i in range(len(labix))])
  print('cep',n,'hi',hi,'dim',feats[0].shape[1],'acc',acc,'top5',top5,'sec',time.time()-t0,flush=True)
