# Segmental exact-phone decoding of context-independent posterior trajectories.
# Compares DTW with strict monotonic partition decoding and duration priors.
import sys,json,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_teacher_rules as B
from build_rule_artifacts import readwav
from numba import njit,prange
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');train=[x for x in rows if x['split']=='train'];val=[x for x in rows if x['split']=='validation'];model=pickle.load(open('/tmp/msw100-symbolic-mfa-phone-model.pkl','rb'));names=model['names'];ni={k:i for i,k in enumerate(names)};pron=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'];tp=pickle.load(open('/tmp/msw100-mfa-hidden-phone-targets.pkl','rb'))['targets']
def basefor(x):return B.uv_detail(readwav(x['path']),'uv','cep-energy')[0]
def addwin(base,f,past=10,future=10):
 pad=np.pad(base,((past,future),(0,0)),mode='edge');cc=max(0,min(len(base)-1,f))+past
 return pad[cc-past:cc+future+1].reshape(-1)
def posterior(x):
 base=basefor(x);W=np.array([addwin(base,f) for f in range(len(base))],dtype=np.float32);xs=model['scaler'];xp=model['input_pca'];poly=model['poly'];m=model['ridge']
 return ((poly.transform(xp.transform(xs.transform(W)))@m.coef_.T+m.intercept_-model['mean'])/model['std']).astype(np.float32)
# duration stats from hidden-aligned train targets
dur={p:[] for p in names}
for x in train:
 tg=tp[x['id']];lo=min(tg);hi=max(tg)+1;last=None;st=lo
 for f in range(lo,hi):
  p=tg[f]
  if p!=last:
   if last is not None:dur[last].append(f-st)
   last=p;st=f
 dur[last].append(hi-st)
dmu=np.zeros(len(names),dtype=np.float32);dsd=np.ones(len(names),dtype=np.float32)
for k,i in ni.items():
 v=np.array(dur.get(k,[5]),dtype=np.float32);dmu[i]=v.mean();dsd[i]=v.std()+0.75
print('posterior extract',flush=True);Zs=[posterior(x) for x in val];lens=np.array([len(z) for z in Zs],dtype=np.int64);maxl=max(lens);K=len(names);E=np.zeros((len(Zs),maxl,K),dtype=np.float32)
for i,z in enumerate(Zs):E[i,:len(z)]=z
labs=sorted(pron);seqs=[[ni.get(p.casefold(),0) for p in pron[lab]['phones']] for lab in labs];starts=np.zeros(len(seqs),dtype=np.int64);flat=[]
for j,s in enumerate(seqs):starts[j]=len(flat);flat.extend(s)
seqids=np.array(flat,dtype=np.int64);slens=np.array([len(x) for x in seqs],dtype=np.int64);labix=np.array([labs.index(x['label']) for x in val])
@njit(cache=True)
def segone(z,seq,dmu,dsd,mode,ldw,temp):
 # z is positive cost already transformed, L x K
 L=z.shape[0];m=len(seq);dp=np.full((m+1,L+1),1e20);dp[0,0]=0.0
 # prefix sums for each needed class laid out flat
 pref=np.zeros((m,L+1))
 for u in range(m):
  s=0.0
  for t in range(L):
   s+=z[t,seq[u]];pref[u,t+1]=s
 for u in range(1,m+1):
  uu=u-1;cl=seq[uu];mu=dmu[cl];sd=dsd[cl]
  for t in range(u,L+1):
   best=1e20
   for s in range(u-1,t):
    ln=t-s
    em=(pref[uu,t]-pref[uu,s])
    if mode==1:em/=ln
    elif mode==2:em/=np.sqrt(ln)
    lc=(ln-mu)*(ln-mu)/(sd*sd)
    val=dp[u-1,s]+em+ldw*lc
    if val<best:best=val
   dp[u,t]=best
 return dp[m,L]/L
@njit(parallel=True,cache=True)
def evalseg(C,Cl,seqids,slens,starts,dmu,dsd,mode,ldw):
 out=np.empty((len(Cl),len(slens)))
 for ii in prange(len(Cl)):
  L=Cl[ii];z=C[ii,:L]
  for j in range(len(slens)):
   seq=seqids[starts[j]:starts[j]+slens[j]]
   out[ii,j]=segone(z,seq,dmu,dsd,mode,ldw,1.0)
 return out
# evaluate transforms; expensive, cache cost arrays per temp
for temp in [0.5,1.0]:
 C=np.empty_like(E)
 for i,z in enumerate(Zs):
  zz=z/temp;zz=zz-zz.max(1,keepdims=True);p=np.exp(zz);p=p/p.sum(1,keepdims=True);C[i,:len(z)]=-np.log(p+1e-8)
 for mode in [0,1,2]:
  for ldw in [0.0,0.5]:
   t=time.time();S=evalseg(C,lens,seqids,slens,starts,dmu,dsd,mode,ldw);acc=np.mean(np.argmin(S,1)==labix);top5=np.mean([labix[i] in np.argsort(S[i])[:5] for i in range(len(S))]);print('seg temp',temp,'mode',mode,'ldw',ldw,'validation',acc,'top5',top5,'sec',time.time()-t,flush=True)
   np.savez(f'/tmp/msw100-mfa-phone-seg-t{temp}-m{mode}-d{ldw}.npz',S=S,labs=np.array(labs),true=np.array([x['label'] for x in val]))
