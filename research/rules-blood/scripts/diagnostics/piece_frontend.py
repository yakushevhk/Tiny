# Shared extraction-matched frontend for piece-posterior validation.
# Guarantees train/eval feature consistency independent of the legacy phone-scan pipeline.
import os,sys,numpy as np
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from msc_features import frames_from_pcm,cmvn,frames_mel_from_pcm
from build_rule_artifacts import readwav

def speech_segment_robust(feat,rel=float(os.environ.get("TRIMREL","1e-9")),pad=6,min_frames=4,q=0.98):
 if len(feat)==0:return feat,0,0
 e=feat[:,13];ref=float(np.quantile(e,q));ids=np.where(e>=ref+np.log(rel))[0]
 if len(ids)==0:return feat,0,len(feat)
 a=max(0,int(ids[0])-pad);b=min(len(feat),int(ids[-1])+pad+1)
 if b-a<min_frames:
  c=(a+b)//2;a=max(0,c-min_frames//2);b=min(len(feat),a+min_frames)
 return feat[a:b],a,b

def uv_detail(x):
 raw=frames_from_pcm(x);tr,a,b=speech_segment_robust(raw)
 trmel=frames_mel_from_pcm(x)[a:b] if os.environ.get('MELFEAT','0')!='0' else None
 if os.environ.get('SPEECHNORM','0')!='0':
  e0=tr[:,13].astype(float);thr=np.quantile(e0,float(os.environ.get('SNORMQ','0.6')));amask=e0>=thr
  if amask.sum()<8:amask=np.ones(len(tr),dtype=bool)
 if os.environ.get('MELFEAT','0')!='0':
  # log-mel filterbank frontend: 26 band energies speech-anchored normalized.
  mel0=trmel[:,:26].astype(float);mu=mel0[amask].mean(0);sd=mel0[amask].std(0)+1e-6
  mel=(mel0-mu)/sd
  zc=trmel[:,27].astype(float)
  e=(e0-e0[amask].mean())/(e0[amask].std()+1e-6);e=np.maximum(e,float(os.environ.get('SNORMFLOOR','-3')))
  zc=(zc-zc[amask].mean())/(zc[amask].std()+1e-6);zc=np.maximum(zc,-3.0)
  return np.concatenate([mel,(0.5*e)[:,None],(0.5*zc)[:,None]],axis=1),a,b
  cep0=tr[:,:13].astype(float);mu=cep0[amask].mean(0);sd=cep0[amask].std(0)+1e-6
  base=(cep0-mu)/sd
  w=np.array([1.0]*5+[0.55]*8);cep=base*w
  zc=tr[:,14].astype(float)
  e=(e0-e0[amask].mean())/(e0[amask].std()+1e-6);e=np.maximum(e,float(os.environ.get('SNORMFLOOR','-3')))
  zc=(zc-zc[amask].mean())/(zc[amask].std()+1e-6);zc=np.maximum(zc,-3.0)
  return np.concatenate([cep,(0.5*e)[:,None],(0.5*zc)[:,None]],axis=1),a,b
 z=cmvn(tr)[:,:13];sd=z.std(axis=0)+1e-6;base=z/sd
 w=np.array([1.0]*5+[0.55]*8);cep=base[:,:13]*w
 e=tr[:,13].astype(float);zc=tr[:,14].astype(float)
 e=(e-e.mean())/(e.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
 return np.concatenate([cep,(0.5*e)[:,None],(0.5*zc)[:,None]],axis=1),a,b

def ctx2(base):
 cw=int(os.environ.get('CTXW','2'))
 pad=np.pad(base,((cw,cw),(0,0)),mode='edge')
 return np.stack([np.concatenate([pad[i+j] for j in range(2*cw+1)]) for i in range(len(base))],axis=0).astype(np.float32)

def build_Z(wavpath):
 base,a,b=uv_detail(readwav(wavpath));return ctx2(base),a,b
