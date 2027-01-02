# Prototype anti-lexicon competition over spotted candidate intervals.
# Offline research only: evaluates whether broad teacher-derived explicit vocabulary
# competition rejects morphological false accepts better than filler-only margins.
import sys,json,pickle,time,collections
import numpy as np
from numba import njit,prange
sys.path.insert(0,'/tmp')
import anti_lexicon_lib as AL
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from build_fleurs_phone_rules import load_entries

@njit(cache=True)
def strict_cost_cp(E,P,seq,typ):
 T=len(E);m=len(seq);INF=1e90
 if T<m:return INF
 P0=np.full((m,T),INF)
 if typ[0]==0:P0[0,0]=E[0,seq[0]]
 else:P0[0,0]=P[0,seq[0]]
 for t in range(1,T):
  if typ[0]==0:ec=E[t,seq[0]]
  else:ec=P[t,seq[0]]
  P0[0,t]=P0[0,t-1]+ec
  lim=m
  if t+1<m:lim=t+1
  for u in range(1,lim):
   if typ[u]==0:ec=E[t,seq[u]]
   else:ec=P[t,seq[u]]
   a=P0[u,t-1];b=P0[u-1,t-1]
   P0[u,t]=(a if a<b else b)+ec
 return P0[m-1,T-1]/T
@njit(parallel=True,cache=True)
def all_word_costs(E,P,seqflat,typflat,starts,lens):
 out=np.empty(len(starts))
 for w in prange(len(starts)):
  out[w]=strict_cost_cp(E,P,seqflat[starts[w]:starts[w]+lens[w]],typflat[starts[w]:starts[w]+lens[w]])
 return out


@njit(parallel=True,cache=True)
def direct_cost_matrix(Z,mu,ivar,logn,weights,ids):
 # Numerically stable direct diagonal-Gaussian evaluation. Quadratic expansion by BLAS
 # is faster but catastrophically cancels large positive/negative terms for these features.
 out=np.empty((len(Z),len(ids)),dtype=np.float32)
 for ii in prange(len(ids)):
  k=ids[ii]
  for t in range(len(Z)):
   best=1e100
   for q in range(mu.shape[1]):
    c=0.0
    for d in range(mu.shape[2]):
     x=Z[t,d];diff=x-mu[k,q,d];c+=diff*diff*ivar[k,q,d]+logn[k,q,d]
    total=0.5*c-weights[k,q]
    if total<best:best=total
   out[t,ii]=best
 return out

def decomp(mu,var,weights,ids):
 # Quadratic expansion of diagonal mixture NLL, constant offset common to all candidates omitted only if identical.
 U=len(ids);M=mu.shape[1];D=mu.shape[2]
 mm=mu[ids].reshape(U*M,D).astype(np.float32);vv=var[ids].reshape(U*M,D).astype(np.float32);ww=weights[ids].reshape(U*M).astype(np.float32)
 lin=(-mm/vv).astype(np.float32)
 quad=(0.5/vv).astype(np.float32)
 const=(0.5*((mm*mm)/vv+np.log(vv)).sum(axis=1)-ww).astype(np.float32)
 return lin,quad,const

def costmat(Z,lin,quad,const,U,M):
 A=Z@lin.T+(Z*Z)@quad.T+const
 return A.reshape(len(Z),U,M).min(axis=2).astype(np.float32)

def build_antivocab(model,pmf,minfreq=5):
 entries=load_entries();counts=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-upstream-vocabulary-adapttrain.json'))
 words=sorted(w for w,v in counts.items() if v>=minfreq and w in entries)
 build=AL.sequence_builder(model,pmf)
 seqs=[];types=[];exact=[];phone=[];fb=[]
 for w in words:
  s,t,f,m=build(w,entries);seqs.append(s);types.append(t);fb.append(f);exact.extend(k for k,z in zip(s,t) if z==0);phone.extend(k for k,z in zip(s,t) if z==1)
 ue=np.array(sorted(set(exact)),dtype=np.int64);up=np.array(sorted(set(phone)),dtype=np.int64)
 er={k:i for i,k in enumerate(ue)};pr={k:i for i,k in enumerate(up)}
 flat=[];tf=[];starts=[];lens=[]
 for s,t in zip(seqs,types):
  starts.append(len(flat));lens.append(len(s))
  for k,z in zip(s,t):
   flat.append(er[k] if z==0 else pr[k]);tf.append(z)
 return {'words':words,'seqflat':np.array(flat,dtype=np.int32),'typflat':np.array(tf,dtype=np.int8),'starts':np.array(starts,dtype=np.int32),'lens':np.array(lens,dtype=np.int32),'ue':ue,'up':up,'fallback':fb,'entries':entries,'counts':counts}

def prep_model():
 model=pickle.load(open('/tmp/msw100-triphone-gaussian-expanded16-adapttrain-ctx6.pkl','rb'));pmf=pickle.load(open('/tmp/fleurs-phone-backoff-filler-mix16-adapttrain.pkl','rb'))
 mu=model['mu'].astype(np.float32);var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1;weights=model['weights'].astype(np.float32)
 pmu=pmf['mu'].astype(np.float32);pvar=np.maximum(pmf['var'].astype(np.float32),1e-5);pw=pmf['weights'].astype(np.float32)
 return model,pmf,mu,var.astype(np.float32),weights,pmu,pvar,pw

def prepare_antimodel():
 cache='/tmp/antilexicon-expanded-cache.pkl'
 try:return pickle.load(open(cache,'rb'))
 except:pass
 model,pmf,mu,var,weights,pmu,pvar,pw=prep_model();av=build_antivocab(model,pmf)
 elin,equad,econst=decomp(mu,var,weights,av['ue']);plin,pquad,pconst=decomp(pmu,pvar,pw,av['up'])
 out={'av':av,'elin':elin,'equad':equad,'econst':econst,'plin':plin,'pquad':pquad,'pconst':pconst,'model':model,'pmf':pmf,'mu':mu,'var':var,'weights':weights,'pmu':pmu,'pvar':pvar,'pw':pw}
 pickle.dump(out,open(cache,'wb'));return out

def score_segment(Z,am):
 E=direct_cost_matrix(Z,am['mu'],1/am['var'],np.log(am['var']),am['weights'],am['av']['ue'])
 P=direct_cost_matrix(Z,am['pmu'],1/am['pvar'],np.log(am['pvar']),am['pw'],am['av']['up'])
 return all_word_costs(E,P,am['av']['seqflat'],am['av']['typflat'],am['av']['starts'],am['av']['lens']),E,P
if __name__=='__main__':
 t=time.time();am=prepare_antimodel();print('loaded antimodel',len(am['av']['words']),'words exactclasses',len(am['av']['ue']),'sec',time.time()-t)
 # Oracle morphology check via one synthetic fixed interval loaded by external driver in later experiments.
 print('cache ready')
