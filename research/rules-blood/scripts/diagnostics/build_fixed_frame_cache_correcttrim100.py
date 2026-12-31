# Fixed-normalization central-frame cache control for compositional Gaussian rules.
# Unlike per-utterance UV, normalization statistics are global train-only constants.
import sys,json,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
from build_rule_artifacts import readwav
from msc_features import frames_from_pcm,speech_segment,CEP
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');train=[x for x in rows if x['split']=='train']
art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-pieces-compositional.json'))
tp=pickle.load(open('/tmp/msw100-mfa-uniform-phone-targets.pkl','rb'))
# First pass: train-only raw cepstral statistics after deterministic speech trimming.
t=time.time();cnt=0;sm=np.zeros(CEP);sq=np.zeros(CEP)
rawrows=[]
for x in train:
 raw=frames_from_pcm(readwav(x['path']));tr,a,b=speech_segment(raw,rel=0.02,pad=6)
 z=tr[:,:CEP];cnt+=len(z);sm+=z.sum(0);sq+=(z*z).sum(0);rawrows.append((x['id'],tr))
mean=sm/cnt;sd=np.sqrt(sq/cnt-mean*mean)+1e-6
print('fixed frontend stats frames',cnt,'mean0',mean[:3],'sd0',sd[:3],'sec',time.time()-t,flush=True)
# Second pass: fixed-normalize cepstra, append per-utterance normalized energy/ZCR exactly like cep-energy mode.
X=[];lens=[];ids=[]
w=np.array([1.0]*5+[0.55]*8)
for rid,tr in rawrows:
 base=(tr[:,:CEP]-mean)/sd;base=base[:,:13]*w
 e=tr[:,CEP].astype(float);zc=tr[:,CEP+1].astype(float)
 e=(e-e.mean())/(e.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
 z=np.concatenate([base,(0.5*e)[:,None],(0.5*zc)[:,None]],axis=1).astype(np.float32)
 pos=tp['postargets'][rid];lo=min(pos);hi=max(pos)+1;idsel=np.clip(np.arange(lo,hi),0,len(z)-1);z=z[idsel]
 X.append(z);lens.append(len(z));ids.append(rid)
X=np.concatenate(X,axis=0)
print('fixed cache',X.shape,'frames',len(X),'sec',time.time()-t,flush=True)
pickle.dump({'X':X,'lens':np.array(lens),'ids':ids,'mean':mean.astype(np.float32),'sd':sd.astype(np.float32)},open('/tmp/msw100-fixed15-correcttrim-frame-cache.pkl','wb'))
print('total',sum(lens),'expected-cache-order-frames 612651')
