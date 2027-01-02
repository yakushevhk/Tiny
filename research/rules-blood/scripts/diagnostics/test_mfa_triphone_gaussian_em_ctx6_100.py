# Explicit Viterbi/EM re-alignment of pronunciation states for the compositional Gaussian rules.
# Uses the fixed correct-trim ctx2..ctx6 Gaussian model only as an initial alignment hypothesis;
# no neural/teacher inference is present in the resulting acoustic parameters.
import sys,json,pickle,numpy as np,time,os
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_teacher_rules as B
from build_rule_artifacts import readwav
from sklearn.cluster import KMeans
from numba import njit,prange
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');train=[x for x in rows if x['split']=='train'];val=[x for x in rows if x['split']=='validation'];art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-pieces-compositional.json'));pron=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'];model=pickle.load(open('/tmp/msw100-triphone-gaussian-correcttrim-ctx6-mix8.pkl','rb'));names=model['names'];ni={k:i for i,k in enumerate(names)};nph=model['nphases']
def basekey(phones,u):
 p=phones[u];l='<w>' if u==0 else phones[u-1];r='</w>' if u+1==len(phones) else phones[u+1];return l+'|'+p+'|'+r
def seqfor(lab):
 phones=[p.casefold() for p in pron[lab]['phones']];out=[]
 for u,p in enumerate(phones):
  bk=basekey(phones,u)
  for q in range(nph.get(bk,1)):out.append(ni.get(bk+'#p'+str(q),0))
 return out
def basefor(x):
 z=B.uv_detail(readwav(x['path']),'uv','cep-energy',trim_rel=0.02,trim_pad=6)[0];pad=np.pad(z,((6,6),(0,0)),mode='edge');return np.stack([np.concatenate([pad[i+j] for j in range(13)]) for i in range(len(z))],axis=0).astype(np.float32)
@njit(cache=True)
def emission(z,seq,mu,ivar,logn,weights):
 L=len(z);m=len(seq);out=np.empty((m,L+1),dtype=np.float32)
 for u in range(m):
  k=seq[u];acc=0.0;out[u,0]=0.0
  for f in range(L):
   best=1e30
   for q in range(mu.shape[1]):
    c=0.0;base=(k*mu.shape[1]+q)*mu.shape[2]
    # arrays are flattened class-major in the same layout as export: emulate indexed access directly
    for d in range(z.shape[1]):
     x=z[f,d]-mu[k,q,d];c+=x*x*ivar[k,q,d];c+=logn[k,q,d]
    c=0.5*c-weights[k,q]
    if c<best:best=c
   acc+=best;out[u,f+1]=acc
 return out
@njit(cache=True)
def alignone(z,seq,mu,ivar,logn,weights):
 L=len(z);m=len(seq);pref=emission(z,seq,mu,ivar,logn,weights)
 dp=np.full((m+1,L+1),1e20);back=np.zeros((m+1,L+1),dtype=np.int32);dp[0,0]=0.0
 for u in range(1,m+1):
  uu=u-1
  for t in range(u,L+1):
   best=1e20;bs=u-1
   for s in range(u-1,t):
    v=dp[u-1,s]+pref[uu,t]-pref[uu,s]
    if v<best:best=v;bs=s
   dp[u,t]=best;back[u,t]=bs
 out=np.full(L,-1,dtype=np.int32);t=L
 for uu0 in range(m,0,-1):
  s=back[uu0,t]
  for f in range(s,t):out[f]=seq[uu0-1]
  t=s
 return out
@njit(parallel=True,cache=True)
def alignchunk(Zs,Zl,seqids,starts,slens,mu,ivar,logn,weights):
 out=np.full((len(Zl),Zs.shape[1]),-1,dtype=np.int32)
 for i in prange(len(Zl)):
  seq=seqids[starts[i]:starts[i]+slens[i]]
  out[i,:Zl[i]]=alignone(Zs[i,:Zl[i]],seq,mu,ivar,logn,weights)
 return out
# fixed validation sequences
labs=sorted(pron);true=np.array([x['label'] for x in val]);labix=np.array([labs.index(x) for x in true]);vseqs=[seqfor(x) for x in labs];starts=np.zeros(len(vseqs),dtype=np.int64);flat=[]
for j,x in enumerate(vseqs):starts[j]=len(flat);flat.extend(x)
seqids=np.array(flat,dtype=np.int64);slens=np.array([len(x) for x in vseqs],dtype=np.int64)
# strict evaluator copied from the validated correct-trim experiment
@njit(cache=True)
def costrow(z,mu,ivar,logn,weights):
 K=mu.shape[0];out=np.empty((len(z),K),dtype=np.float32)
 for f in range(len(z)):
  for k in range(K):
   best=1e30
   for q in range(mu.shape[1]):
    c=0.0
    for d in range(z.shape[1]):
     x=z[f,d]-mu[k,q,d];c+=x*x*ivar[k,q,d];c+=logn[k,q,d]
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
    v=dp[u-1,s]+pref[uu,t]-pref[uu,s]
    if v<best:best=v
   dp[u,t]=best
 return dp[m,L]/L
@njit(parallel=True,cache=True)
def evalseg(Zs,Zl,seqids,slens,starts,mu,ivar,logn,weights):
 out=np.empty((len(Zl),len(slens)))
 for ii in prange(len(Zl)):
  z=costrow(Zs[ii,:Zl[ii]],mu,ivar,logn,weights)
  for j in range(len(slens)):
   out[ii,j]=segone(z,seqids[starts[j]:starts[j]+slens[j]])
 return out

def train_mix(classframes,mix=8):
 K=len(names);D=195;mu=np.zeros((K,mix,D),dtype=np.float32);var=np.ones((K,mix,D),dtype=np.float32);weights=np.zeros((K,mix),dtype=np.float32)
 for k in names:
  ki=ni[k];X=np.array(classframes.get(k,[]),dtype=np.float32)
  if len(X)==0:X=np.zeros((1,D),dtype=np.float32)
  if len(X)<=mix:cents=np.zeros((mix,D),dtype=np.float32);cents[:]=X.mean(0);lab=np.zeros(len(X),dtype=int)
  else:km=KMeans(n_clusters=mix,n_init=3,random_state=0).fit(X);lab=km.labels_
  for q in range(mix):
   z=X[lab==q] if len(X)>mix else X
   if len(z)==0:z=X
   mu[ki,q]=z.mean(0);var[ki,q]=z.var(0)+0.03;weights[ki,q]=np.log(len(z)/len(X)+1e-6)
 return mu,var,weights

t0=time.time();mu0=model['mu'];var0=np.maximum(model['var']*0.75-0.03,1e-5)+0.1;ivar0=1/var0;logn0=np.log(var0);weights0=model['weights'].astype(np.float32)
print('start alignment extraction',flush=True)
classframes={k:[] for k in names};chunk=int(os.environ.get('EM_CHUNK','1000'));maxrows=int(os.environ.get('EM_MAXROWS','999999'));used=train[:maxrows]
for ci in range(0,len(used),chunk):
 part=used[ci:ci+chunk];feats=[];sl=[];fl=[]
 for x in part:
  z=basefor(x);feats.append(z);sq=seqfor(x['label']);sl.append(len(sq));fl.extend(sq)
 maxl=max(map(len,feats));Zs=np.zeros((len(feats),maxl,195),dtype=np.float32);Zl=np.array([len(x) for x in feats],dtype=np.int64)
 for i,z in enumerate(feats):Zs[i,:len(z)]=z
 st=np.zeros(len(part),dtype=np.int64);off=0
 for i in range(len(part)):st[i]=off;off+=sl[i]
 sqids=np.array(fl,dtype=np.int64);slens=np.array(sl,dtype=np.int64)
 A=alignchunk(Zs,Zl,sqids,st,slens,mu0,ivar0,logn0,weights0)
 for i,z in enumerate(feats):
  for f in range(Zl[i]):
   k=int(A[i,f])
   if k>=0:classframes[names[k]].append(z[f])
 print('aligned chunk',ci+len(part),'sec',time.time()-t0,flush=True)
 del Zs,feats,A
print('alignment complete sec',time.time()-t0,'frames',sum(len(v) for v in classframes.values()),flush=True)
mu,var,weights=train_mix(classframes,8)
# validation strict with the same effective variance calibration as the initial ctx6 model
feats=[basefor(x) for x in val];maxl=max(len(x) for x in feats);Zs=np.zeros((len(feats),maxl,195),dtype=np.float32);Zl=np.array([len(x) for x in feats],dtype=np.int64)
for i,z in enumerate(feats):Zs[i,:len(z)]=z
var2=np.maximum(var*0.75-0.03,1e-5)+0.1;ivar=1/var2;logn=np.log(var2)
t=time.time();S=evalseg(Zs,Zl,seqids,slens,starts,mu,ivar,logn,weights.astype(np.float32));acc=np.mean(np.argmin(S,1)==labix);top5=np.mean([labix[i] in np.argsort(S[i])[:5] for i in range(len(S))]);print('em1 ctx6 strict validation',acc,'top5',top5,'evalsec',time.time()-t,'totalsec',time.time()-t0,flush=True)
np.savez('/tmp/msw100-explicit-triphone-gaussian-em1-ctx6-validation.npz',S=S,labs=np.array(labs),true=true)
pickle.dump({'names':names,'mu':mu,'var':var,'weights':weights,'nphases':nph},open('/tmp/msw100-triphone-gaussian-em1-ctx6-mix8.pkl','wb'))
