# Shared anti-lexicon sequence construction and strict segmental scoring.
# Exact triphone states are used where available; uncovered phones back off explicitly
# to context-marginalized phone/phase mixtures rather than being silently dropped.
import sys,json,pickle,re,collections
import numpy as np
from numba import njit
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from build_fleurs_phone_rules import load_entries

@njit(cache=True)
def classcost(z,mu,ivar,logn,weights,k):
 best=1e100
 for q in range(mu.shape[1]):
  c=0.0
  for d in range(mu.shape[2]):
   x=z[d];diff=x-mu[k,q,d];c+=diff*diff*ivar[k,q,d]+logn[k,q,d]
  total=0.5*c-weights[k,q]
  if total<best:best=total
 return best
@njit(cache=True)
def strict_cost_mixed(Z,seq,typ,mu,ivar,logn,weights,pmu,pivar,plogn,pw):
 T=len(Z);m=len(seq);INF=1e90
 if T<m:return INF
 P=np.full((m,T),INF)
 defless=0
 # first frame
 k=seq[0]
 if typ[0]==0:P[0,0]=classcost(Z[0],mu,ivar,logn,weights,k)
 else:P[0,0]=classcost(Z[0],pmu,pivar,plogn,pw,k)
 for t in range(1,T):
  k=seq[0]
  if typ[0]==0:ec=classcost(Z[t],mu,ivar,logn,weights,k)
  else:ec=classcost(Z[t],pmu,pivar,plogn,pw,k)
  P[0,t]=P[0,t-1]+ec
  lim=min(m,t+1)
  for u in range(1,lim):
   k=seq[u]
   if typ[u]==0:ec=classcost(Z[t],mu,ivar,logn,weights,k)
   else:ec=classcost(Z[t],pmu,pivar,plogn,pw,k)
   a=P[u,t-1];b=P[u-1,t-1]
   P[u,t]=ec+(a if a<b else b)
 return P[m-1,T-1]/T

def load_models(adapt=False):
 suff='-adapttrain' if adapt else ''
 mp=f'/tmp/msw100-triphone-gaussian-hybrid16-upstream-vf003{suff}-ctx6.pkl' if adapt else '/tmp/msw100-triphone-gaussian-hybrid16-upstream-vf003-ctx6.pkl'
 pp=f'/tmp/fleurs-phone-backoff-filler-mix16{suff}.pkl'
 model=pickle.load(open(mp,'rb'));pmf=pickle.load(open(pp,'rb'))
 mu=model['mu'];var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1;ivar=1/var;logn=np.log(var);weights=model['weights'].astype(np.float32)
 pmu=pmf['mu'].astype(np.float32);pvar=np.maximum(pmf['var'].astype(np.float32),1e-5);pivar=1/pvar;plogn=np.log(pvar);pw=pmf['weights'].astype(np.float32)
 return model,pmf,(mu,ivar,logn,weights,pmu,pivar,plogn,pw)

def sequence_builder(model,pmf):
 names=model['names'];ni={k:i for i,k in enumerate(names)};nph=model['nphases'];pnames=pmf['names'];pni={k:i for i,k in enumerate(pnames)}
 def seqword(word,entries):
  phones=[p.casefold() for p in entries[word]];seq=[];typ=[];fallback=0;missing=[]
  for u,p in enumerate(phones):
   bk=('<w>' if u==0 else phones[u-1])+'|'+p+'|'+('</w>' if u+1==len(phones) else phones[u+1]);keys=[bk+'#p'+str(q) for q in range(nph.get(bk,1))]
   if all(k in ni for k in keys):
    for k in keys:seq.append(ni[k]);typ.append(0)
   else:
    pkeys=sorted([k for k in pnames if k.startswith(p+'#p')],key=lambda x:int(x.rsplit('#p',1)[1]))
    if not pkeys:missing.append(bk);continue
    for k in pkeys:seq.append(pni[k]);typ.append(1)
    fallback+=1;missing.extend(keys)
  return np.array(seq,dtype=np.int64),np.array(typ,dtype=np.int64),fallback,missing
 return seqword

def frequency_vocab(minfreq=5,extra=None):
 rows=[json.loads(x) for x in open('/tmp/fleurs-ru-upstream-train-pure-pcm16-manifest.jsonl')];c=collections.Counter()
 for r in rows:c.update(re.findall('[а-яё]+',r['ref'].casefold()))
 entries=load_entries();ws=sorted(w for w,v in c.items() if v>=minfreq and w in entries)
 if extra:ws=sorted(set(ws)|set(extra))
 return ws,entries
