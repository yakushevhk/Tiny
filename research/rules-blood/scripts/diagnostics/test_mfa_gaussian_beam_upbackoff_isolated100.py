# Time-synchronous beam control for the strict explicit Gaussian lexicon.
# Measures whether beam/Viterbi state pruning can preserve strict segmental accuracy.
import sys,json,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_teacher_rules as B
from build_rule_artifacts import readwav
from numba import njit,prange
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');val=[x for x in rows if x['split']=='validation'];pron=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'];model=pickle.load(open('/tmp/msw100-triphone-gaussian-hybrid16-upstream-backoff-vf010-ctx6.pkl','rb'));names=model['names'];ni={k:i for i,k in enumerate(names)};nph=model['nphases'];mu=model['mu'];var=model['var'];weights=model['weights']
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
def beamone(C,seqids,starts,slens,owner,first,last,beam):
 T=len(C);S=len(seqids);INF=1e20
 prev=np.full(S,INF);cur=np.full(S,INF)
 # first frame: only the first phase state of each word can consume input.
 for w in range(len(slens)):
  h=starts[w];prev[h]=C[0,seqids[h]]
 active=np.empty(S,dtype=np.int64)
 for t in range(1,T):
  for i in range(S):cur[i]=INF
  # exact deterministic Viterbi propagation before pruning.
  for w in range(len(slens)):
  # placeholder replaced below by flattened loops
   pass
  for h in range(S):
   # stay in h
   v=prev[h]+C[t,seqids[h]]
   if v<cur[h]:cur[h]=v
   # advance from preceding phase within the same word
   w=owner[h]
   if h>starts[w]:
    v=prev[h-1]+C[t,seqids[h]]
    if v<cur[h]:cur[h]=v
  # beam prune globally after exact propagation
  nact=0
  if beam<S:
   # copy indices of finite states then partial sort through full argsort (prototype only)
   ids=np.argsort(cur)
   lim=beam
   keep=np.zeros(S,dtype=np.uint8)
   for z in range(lim):
    if cur[ids[z]]<INF:keep[ids[z]]=1
   for h in range(S):
    if keep[h]==0:cur[h]=INF
  for h in range(S):prev[h]=cur[h]
 out=np.full(len(slens),INF)
 for w in range(len(slens)):out[w]=prev[last[w]]/T
 return out
@njit(parallel=True,cache=True)
def evalbeam(Zs,Zl,seqids,starts,slens,owner,first,last,mu,ivar,logn,weights,beam):
 out=np.empty((len(Zl),len(slens)))
 for ii in prange(len(Zl)):
  C=costrow(Zs[ii,:Zl[ii]],mu,ivar,logn,weights)
  out[ii]=beamone(C,seqids,starts,slens,owner,first,last,beam)
 return out
labs=sorted(pron);seqs=[seqfor(x) for x in labs];starts=[];flat=[];owner=[];first=[];last=[]
for j,s in enumerate(seqs):
 starts.append(len(flat));first.append(len(flat));last.append(len(flat)+len(s)-1)
 for z in s:flat.append(z);owner.append(j)
seqids=np.array(flat,dtype=np.int64);starts=np.array(starts,dtype=np.int64);slens=np.array([len(x) for x in seqs],dtype=np.int64);owner=np.array(owner,dtype=np.int64);first=np.array(first,dtype=np.int64);last=np.array(last,dtype=np.int64)
var=np.maximum(var*0.75-0.03,1e-5)+0.1;ivar=1/var;logn=np.log(var);weights=weights.astype(np.float32)
feats=[basefor(x) for x in val];maxl=max(len(x) for x in feats);Zs=np.zeros((len(feats),maxl,mu.shape[2]),dtype=np.float32);Zl=np.array([len(x) for x in feats],dtype=np.int64)
for i,z in enumerate(feats):Zs[i,:len(z)]=z
true=np.array([x['label'] for x in val]);ix=np.array([labs.index(x) for x in true])
for beam in [25,50,100,200,500,10000]:
 t=time.time();S=evalbeam(Zs,Zl,seqids,starts,slens,owner,first,last,mu,ivar,logn,weights,beam);print('gaussian ctx6 upbackoff isolated beam',beam,'validation',np.mean(np.argmin(S,1)==ix),'top5',np.mean([ix[i] in np.argsort(S[i])[:5] for i in range(len(S))]),'sec',time.time()-t,flush=True);np.savez(f'/tmp/msw100-gaussian-upbackoff-beam{beam}-validation.npz',S=S,labs=np.array(labs),true=true)
