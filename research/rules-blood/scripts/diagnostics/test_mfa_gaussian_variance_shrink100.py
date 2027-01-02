# Variance calibration sweep for best explicit Gaussian rules.
import sys,json,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_teacher_rules as B
from build_rule_artifacts import readwav
from numba import njit,prange
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');val=[x for x in rows if x['split']=='validation'];pron=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'];tp=pickle.load(open('/tmp/msw100-mfa-uniform-phone-targets.pkl','rb'));model=pickle.load(open('/tmp/msw100-triphone-gaussian-ctx2-mix8.pkl','rb'));names=model['names'];ni={k:i for i,k in enumerate(names)};nph=model['nphases'];mu=model['mu'];var0=model['var'];weights=model['weights']
def basekey(phones,u):
 p=phones[u];l='<w>' if u==0 else phones[u-1];r='</w>' if u+1==len(phones) else phones[u+1];return l+'|'+p+'|'+r
def seqfor(lab):
 phones=[p.casefold() for p in pron[lab]['phones']];out=[]
 for u,p in enumerate(phones):
  bk=basekey(phones,u)
  for q in range(nph.get(bk,1)):out.append(ni.get(bk+'#p'+str(q),0))
 return out
def basefor(x):return B.uv_detail(readwav(x['path']),'uv','cep-energy')[0]
def encbase(base):
 pad=np.pad(base,((2,2),(0,0)),mode='edge');return np.stack([np.concatenate([pad[i],pad[i+1],pad[i+2],pad[i+3],pad[i+4]]) for i in range(len(base))],axis=0).astype(np.float32)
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
def segone(z,seq):
 L=len(z);m=len(seq);dp=np.full((m+1,L+1),1e20);dp[0,0]=0.0;pref=np.zeros((m,L+1))
 for u in range(m):
  s=0.0
  for t in range(L):s+=z[t,seq[u]];pref[u,t+1]=s
 for u in range(1,m+1):
  uu=u-1
  for t in range(u,L+1):
   best=1e20
   for s in range(u-1,t):
    val=dp[u-1,s]+pref[uu,t]-pref[uu,s]
    if val<best:best=val
   dp[u,t]=best
 return dp[m,L]/L
@njit(parallel=True,cache=True)
def evalseg(Zs,Zl,seqids,slens,starts,mu,ivar,logn,weights):
 out=np.empty((len(Zl),len(slens)))
 for ii in prange(len(Zl)):
  z=costrow(Zs[ii,:Zl[ii]],mu,ivar,logn,weights)
  for j in range(len(slens)):
   seq=seqids[starts[j]:starts[j]+slens[j]];out[ii,j]=segone(z,seq)
 return out
efeats=[encbase(basefor(x)) for x in val];maxl=max(len(x) for x in efeats);Zs=np.zeros((len(efeats),maxl,mu.shape[2]),dtype=np.float32);Zl=np.array([len(x) for x in efeats],dtype=np.int64)
for i,z in enumerate(efeats):Zs[i,:len(z)]=z
labs=sorted(pron);seqs=[seqfor(x) for x in labs];starts=np.zeros(len(seqs),dtype=np.int64);flat=[]
for j,s in enumerate(seqs):starts[j]=len(flat);flat.extend(s)
seqids=np.array(flat,dtype=np.int64);slens=np.array([len(x) for x in seqs],dtype=np.int64);true=np.array([x['label'] for x in val]);ix=np.array([labs.index(x) for x in true])
gvar=var0.mean((0,1))
for scale,floor,tag in [(0.0,0.0,'')]:pass
for shrink in [0.1,0.25,0.5,0.75]:
 var=(1-shrink)*np.maximum(var0-0.03,1e-5)+shrink*gvar+0.01;ivar=1/var;logn=np.log(var);t=time.time();S=evalseg(Zs,Zl,seqids,slens,starts,mu,ivar.astype(np.float32),logn.astype(np.float32),weights.astype(np.float32));print('var shrink',shrink,'validation',np.mean(np.argmin(S,1)==ix),'top5',np.mean([ix[i] in np.argsort(S[i])[:5] for i in range(len(S))]),'sec',time.time()-t,flush=True)
for floor in [0.08,0.12,0.15]:
 var=np.maximum(var0-0.03,1e-5)+floor;ivar=1/var;logn=np.log(var);t=time.time();S=evalseg(Zs,Zl,seqids,slens,starts,mu,ivar.astype(np.float32),logn.astype(np.float32),weights.astype(np.float32));print('var floorfine',floor,'validation',np.mean(np.argmin(S,1)==ix),'top5',np.mean([ix[i] in np.argsort(S[i])[:5] for i in range(len(S))]),'sec',time.time()-t,flush=True)
