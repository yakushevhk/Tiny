# Strict segmental decoding controls for explicit triphone Gaussian emissions.
import sys,json,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_teacher_rules as B
from build_rule_artifacts import readwav
from numba import njit,prange
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');train=[x for x in rows if x['split']=='train'];val=[x for x in rows if x['split']=='validation'];tp=pickle.load(open('/tmp/msw100-mfa-uniform-phone-targets.pkl','rb'));art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-pieces-compositional.json'));segbyid={r['id']:r for r in art['provenance']['used_rows']};pron=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'];model=pickle.load(open('/tmp/msw100-triphone-gaussian-correcttrim-cep20-ctx2-mix8.pkl','rb'));names=model['names'];ni={k:i for i,k in enumerate(names)};nph=model['nphases'];mu=model['mu'];var=model['var'];weights=model['weights'];byid={x['id']:x for x in train}
def rowdata(rid):
 x=byid[rid];phones=[p.casefold() for p in pron[x['label']]['phones']];pos=tp['postargets'][rid];bypos={}
 for f,u in pos.items():bypos.setdefault(u,[]).append(f)
 return phones,pos,{u:sorted(v) for u,v in bypos.items()}
def basekey(phones,u):
 p=phones[u];l='<w>' if u==0 else phones[u-1];r='</w>' if u+1==len(phones) else phones[u+1];return l+'|'+p+'|'+r
def seqfor(lab):
 phones=[p.casefold() for p in pron[lab]['phones']];out=[]
 for u,p in enumerate(phones):
  bk=basekey(phones,u)
  for q in range(nph.get(bk,1)):out.append(ni.get(bk+'#p'+str(q),0))
 return out
def basefor(x):return cep20_detail(readwav(x['path']))
def encbase(base):
 pad=np.pad(base,((2,2),(0,0)),mode='edge');return np.stack([np.concatenate([pad[i],pad[i+1],pad[i+2],pad[i+3],pad[i+4]]) for i in range(len(base))],axis=0).astype(np.float32)
# duration per emitted phase class
durs={i:[] for i in range(len(names))}
for x in train:
 phones,pos,bypos=rowdata(x['id'])
 for u,arr in bypos.items():
  bk=basekey(phones,u);pc=nph.get(bk,1)
  for q in range(pc):
   aa=arr[0]+int(round(len(arr)*q/pc));bb=arr[0]+int(round(len(arr)*(q+1)/pc));cls=ni.get(bk+'#p'+str(q),0)
   if cls in durs:durs[cls].append(max(1,bb-aa))
dmu=np.ones(len(names),dtype=np.float32)*2;dsd=np.ones(len(names),dtype=np.float32)
for c,v in durs.items():
 if v:dmu[c]=np.mean(v);dsd[c]=np.std(v)+0.65
@njit(cache=True)
def costrow(z,mu,ivar,logn,weights):
 K=mu.shape[0];out=np.empty((len(z),K),dtype=np.float32)
 for f in range(len(z)):
  for k in range(K):
   best=1e30
   for q in range(mu.shape[1]):
    c=0.0
    for d in range(z.shape[1]):
     x=z[f,d]-mu[k,q,d];c+=x*x*ivar[k,q,d]
     c+=logn[k,q,d]
    c=0.5*c-weights[k,q]
    if c<best:best=c
   out[f,k]=best
 return out
@njit(cache=True)
def segone(z,seq,dmu,dsd,ldw):
 L=len(z);m=len(seq);dp=np.full((m+1,L+1),1e20);dp[0,0]=0.0;pref=np.zeros((m,L+1))
 for u in range(m):
  s=0.0
  for t in range(L):s+=z[t,seq[u]];pref[u,t+1]=s
 for u in range(1,m+1):
  uu=u-1;cl=seq[uu]
  for t in range(u,L+1):
   best=1e20
   for s in range(u-1,t):
    ln=t-s;em=pref[uu,t]-pref[uu,s];lc=(ln-dmu[cl])*(ln-dmu[cl])/(dsd[cl]*dsd[cl]);val=dp[u-1,s]+em+ldw*lc
    if val<best:best=val
   dp[u,t]=best
 return dp[m,L]/L
@njit(parallel=True,cache=True)
def evalseg(Zs,Zl,seqids,slens,starts,dmu,dsd,mu,ivar,logn,weights,ldw):
 out=np.empty((len(Zl),len(slens)))
 for ii in prange(len(Zl)):
  z=costrow(Zs[ii,:Zl[ii]],mu,ivar,logn,weights)
  for j in range(len(slens)):
   seq=seqids[starts[j]:starts[j]+slens[j]];out[ii,j]=segone(z,seq,dmu,dsd,ldw)
 return out
# 20-coefficient cepstral frontend control: keeps more orthogonal spectral detail than the 13-coefficient frontend.
def cep20_detail(x):
 from msc_features import frames_from_pcm,speech_segment,CEP,FRAME_LEN,HOP,FFT_LEN,HAM,MEL,PREEMPH
 import numpy as np
 xx=np.asarray(x,dtype=np.float64);y=np.empty_like(xx);y[0]=xx[0];y[1:]=xx[1:]-PREEMPH*xx[:-1]
 if len(xx)<FRAME_LEN:return np.zeros((0,22))
 nfr=1+(len(xx)-FRAME_LEN)//HOP;idx=np.arange(nfr)[:,None]*HOP+np.arange(FRAME_LEN)[None,:];fy=y[idx];raw=xx[idx]
 zc=np.mean(raw[:,1:]*raw[:,:-1]<0.0,axis=1);ms=np.mean(raw*raw,axis=1)+1e-15
 spec=np.abs(np.fft.rfft(fy*HAM[None,:],FFT_LEN,axis=1))**2;le=np.log(np.maximum(spec@MEL.T,1e-12))
 ii=np.arange(26);dct=np.cos(np.pi/26*(ii[None,:]+0.5)*np.arange(20)[:,None]);cep=le@dct.T
 feat=np.concatenate([cep,np.log(ms)[:,None],zc[:,None]],axis=1)
 dummy=np.zeros((nfr,CEP+2));dummy[:,CEP]=np.log(ms);dummy[:,CEP+1]=zc
 tr,a,b=speech_segment(dummy,rel=0.02,pad=6);z=feat[a:b]
 cz=z[:,:20];cz=(cz-cz.mean(0))/(cz.std(0)+1e-6);w=np.array([1.0]*5+[0.55]*15);cz=cz*w
 e=z[:,20];zc2=z[:,21];e=(e-e.mean())/(e.std()+1e-6);zc2=(zc2-zc2.mean())/(zc2.std()+1e-6)
 return np.concatenate([cz,(0.5*e)[:,None],(0.5*zc2)[:,None]],axis=1)
var=np.maximum(var-0.03,1e-5)+0.1;ivar=1/var;logn=np.log(var);weights=weights.astype(np.float32);efeats=[encbase(basefor(x)) for x in val];maxl=max(len(x) for x in efeats);Zs=np.zeros((len(efeats),maxl,mu.shape[2]),dtype=np.float32);Zl=np.array([len(x) for x in efeats],dtype=np.int64)
for i,z in enumerate(efeats):Zs[i,:len(z)]=z
labs=sorted(pron);seqs=[seqfor(x) for x in labs];starts=np.zeros(len(seqs),dtype=np.int64);flat=[]
for j,s in enumerate(seqs):starts[j]=len(flat);flat.extend(s)
seqids=np.array(flat,dtype=np.int64);slens=np.array([len(x) for x in seqs],dtype=np.int64);true=np.array([x['label'] for x in val]);ix=np.array([labs.index(x) for x in true])
for ldw in [0.1]:
 t=time.time();S=evalseg(Zs,Zl,seqids,slens,starts,dmu,dsd,mu,ivar,logn,weights,ldw);print('correcttrim cep20 ctx2mix8 gaussian segmental ldw',ldw,'validation',np.mean(np.argmin(S,1)==ix),'top5',np.mean([ix[i] in np.argsort(S[i])[:5] for i in range(len(S))]),'sec',time.time()-t,flush=True);np.savez('/tmp/msw100-explicit-triphone-gaussian-correcttrim-cep20-ctx2mix8-segmental-validation.npz',S=S,labs=np.array(labs),true=true)
