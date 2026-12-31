# Validation-only explicit spectral-feature probe: add transparent DSP voicing/frequency/flux evidence to causal cepstra.
import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_causal_speech_rules as C
from build_rule_artifacts import dba,readwav
from msc_features import HAM,FRAME_LEN,HOP,FFT_LEN,CEP,PREEMPH,frames_from_pcm
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
sa=json.load(open('/tmp/rules-msw100-train80-speech-ema.json'));mean=np.array(sa['frontend_train_mean']);scales=np.array(sa['frontend_train_scales'])
def rich_raw(row):
 x=readwav(row['path']);y=np.empty_like(x);y[0]=x[0];y[1:]=x[1:]-PREEMPH*x[:-1]
 nfr=1+(len(x)-FRAME_LEN)//HOP;idx=np.arange(nfr)[:,None]*HOP+np.arange(FRAME_LEN)[None,:]
 fy=y[idx];rawx=x[idx]
 spec=np.abs(np.fft.rfft(fy*HAM[None,:],FFT_LEN,axis=1))**2+1e-15
 freqs=np.arange(FFT_LEN//2+1)*16000/FFT_LEN
 power=spec.sum(1);cent=(spec*freqs).sum(1)/power/8000.0
 spread=np.sqrt((spec*(freqs-cent[:,None]*8000)**2).sum(1)/power)/8000.0
 hf=spec[:,freqs>=4000].sum(1)/power;mf=spec[:,(freqs>=1000)&(freqs<4000)].sum(1)/power;lf=spec[:,freqs<500].sum(1)/power
 band_edges=[0,500,1000,2000,4000,8000];bands=[]
 for q in range(5):bands.append(np.log(spec[:,(freqs>=band_edges[q])&(freqs<band_edges[q+1])].sum(1)/power+1e-8))
 bands=np.array(bands).T
 # normalized spectral flatness in three broad ranges
 flats=[]
 for lo,hi in [(0,1000),(1000,4000),(4000,8000)]:
  z=spec[:,(freqs>=lo)&(freqs<hi)];flats.append(np.exp(np.mean(np.log(z),1))/np.mean(z,1))
 flats=np.array(flats).T
 f15=frames_from_pcm(x);e=f15[:,CEP];ids=np.where(e>=e.max()+np.log(.005))[0];a=max(0,int(ids[0])-6);b=min(len(f15),int(ids[-1])+7)
 extra=np.column_stack([cent,spread,hf,mf,lf,bands,flats])
 return f15[a:b],extra[a:b]
def backward(f):
 out=np.zeros_like(f);out[1:]=f[1:]-f[:-1];return out
def normrows(z):
 return (z-z.mean(0))/(z.std(0)+1e-6)
def make(raw15,extra,mode):
 base=C.ema_transform(raw15,mean,scales,sa['frontend_ema_alpha'],2)
 ee=raw15[:,13].astype(float);zc=raw15[:,14].astype(float);ee=(ee-ee.mean())/(ee.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
 ex=np.column_stack([ee,zc]);n=(len(ex)//2)*2;ex=ex[:n].reshape(n//2,2,2).mean(1)
 sx=extra.copy();n=(len(sx)//2)*2;sx=sx[:n].reshape(n//2,2,sx.shape[1]).mean(1)
 # rows are ratios/log ratios; normalize trajectory, not absolute gain
 sx=normrows(sx)
 L=len(base);ex=ex[:L];sx=sx[:L]
 if len(ex)<L:ex=np.pad(ex,((0,L-len(ex)),(0,0)),mode='edge')
 if len(sx)<L:sx=np.pad(sx,((0,L-len(sx)),(0,0)),mode='edge')
 out=np.concatenate([base,.5*ex[:,0:1],.5*ex[:,1:2]],axis=1)
 if mode=='base':return out
 if mode=='scalars':return np.concatenate([out,.7*sx[:,:5]],axis=1)
 if mode=='bands':return np.concatenate([out,.5*sx[:,5:10]],axis=1)
 if mode=='flat':return np.concatenate([out,.7*sx[:,10:13]],axis=1)
 if mode=='all':return np.concatenate([out,.5*sx],axis=1)
 if mode=='flux':
  bb=backward(out);return np.concatenate([out,.4*bb[:,13:26]],axis=1)
t0=time.time();raw=[rich_raw(x) for x in rows]
outs={}
for mode in ['base','scalars','bands','flat','all','flux']:
 feats=[make(a,b,mode) for a,b in raw]
 templates=[]
 for lab in sorted(set(x['label'] for x in rows)):
  ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab]
  templates.append({'label':lab,'frames':dba([feats[i] for i in ids],iters=4)})
 ev,labs,S=SM.evaluate(rows,feats,templates,'validation');acc=sum(x['correct'] for x in ev)/len(ev);top5=sum(x['true'] in [labs[j] for j in np.argsort(S[k])[:5]] for k,x in enumerate(ev))/len(ev)
 print(mode,acc,'top5',top5,'dim',feats[0].shape[1],'sec',time.time()-t0,flush=True);outs[mode]=(S,labs)
# combine best with teacher var
zt=np.load('/tmp/msw100-teacher-var-validation.npz',allow_pickle=True);St=zt['S'];true=[str(x) for x in zt['true']]
for mode,(S,labs) in outs.items():
 res=[]
 for w in np.linspace(0,1,21):
  Zs=(S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9);Zt=(St-St.mean(1,keepdims=True))/(St.std(1,keepdims=True)+1e-9);Z=(1-w)*Zs+w*Zt
  pred=np.argmin(Z,1);acc=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);res.append((acc,w))
 print(mode,'combo',sorted(res,reverse=True)[:2],flush=True)
