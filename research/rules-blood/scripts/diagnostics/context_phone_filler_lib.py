import numpy as np
from numba import njit,prange

@njit(cache=True)
def cclasscost(x,mu,ivar,logn,weights,k):
 best=1e30
 for q in range(mu.shape[1]):
  d=x-mu[k,q];c=np.sum(logn[k,q]+d*d*ivar[k,q]);sc=weights[k,q]-0.5*c
  if -sc<best:best=-sc
 return best

@njit(cache=True)
def context_loop_prefix(Z,cls,first,last,predlist,predcost,pmu,pivar,plogn,pw,phonepen,enter,costscale,restartpen,midstartpen):
 # Left-context explicit phone-loop filler. States are observed one-sided
 # continuous-speech classes L|left|phone#phase. Transition consistency is
 # enforced because a predecessor ending in phone p may only enter a first state
 # whose left context is p. This is a finite-state compositional unknown-speech
 # background, not a lexical word and not a neural model.
 T=len(Z);S=len(cls);INF=1e20
 prev=np.full(S,INF,dtype=np.float32);F=np.zeros(T,dtype=np.float32);inc=np.zeros(T,dtype=np.float32)
 for t in range(T):
  cur=np.full(S,INF,dtype=np.float32)
  for s in range(S):
   ec=cclasscost(Z[t],pmu,pivar,plogn,pw,cls[s])*costscale
   if t==0:
    if first[s]:cur[s]=enter+ec
    elif midstartpen<1e19:cur[s]=enter+midstartpen+ec
    continue
   v=prev[s]+ec
   if not first[s] and prev[s-1]+ec<v:v=prev[s-1]+ec
   if first[s]:
    best=restartpen+phonepen
    for q in range(predlist.shape[1]):
     pi=predlist[s,q]
     if pi<0:break
     tc=prev[pi]+phonepen+predcost[s,q]
     if tc<best:best=tc
    v2=best+ec
    if v2<v:v=v2
   cur[s]=v
  bestend=INF
  for q in range(S):
   if cur[q]<bestend:bestend=cur[q]
  F[t]=bestend
  inc[t]=bestend if t==0 else bestend-F[t-1]
  prev=cur
 return F,inc

def context_loop_arrays(Z,cm,phone_trans,phonepen=50.0,enter=0.0,per=2):
 names=list(cm['names']);ni={k:i for i,k in enumerate(names)}
 # Parse L|left|phone#phase classes and retain evenly spaced first/last phases.
 grouped={}
 for n in names:
  if not n.startswith('L|'):continue
  base,ph=n.rsplit('#p',1);_,l,p=base.split('|',2);grouped.setdefault((l,p),[]).append((int(ph),n))
 phones=sorted(set(p for l,p in grouped));pindex={p:i for i,p in enumerate(phones)}
 states=[]
 for key in sorted(grouped):
  vals=sorted(grouped[key]);l,p=key
  if len(vals)<per:continue
  qs=sorted(set(int(round(x)) for x in np.linspace(0,len(vals)-1,per)))
  for q in qs:states.append((l,p,q,ni[vals[q][1]]))
 index={ (l,p,q):i for i,(l,p,q,c) in enumerate(states)}
 cls=[];first=[];last=[];preds=[];pcosts=[]
 for l,p,q,c in states:
  cls.append(c);first.append(q==0);last.append(q==states and False)
 # rewrite flags after knowing group sizes: with per=2 q values are endpoint phases,
 # not normalized 0/1, so the first retained state is the first occurrence in each pair.
 cls=[];first=[];last=[];preds=[];pcosts=[]
 for i,(l,p,q,c) in enumerate(states):
  same=[j for j,x in enumerate(states) if x[0]==l and x[1]==p]
  cls.append(c);first.append(i==min(same));last.append(i==max(same))
 # predecessor lists for first states: all last states of pairs whose phone equals
 # this state's left context. Costs use explicit phonotactic phone bigrams when available.
 maxp=max(sum(1 for j,x in enumerate(states) if x[2] if False) for _ in [0]) if False else 0
 outpred=[];outcost=[]
 for i,(l,p,q,c) in enumerate(states):
  if not first[i]:continue
  cand=[]
  for j,(l2,p2,q2,c2) in enumerate(states):
   if last[j] and p2==l:
    tc=0.0
    if phone_trans is not None and l in phone_trans[0] and p in phone_trans[0]:
     tc=float(phone_trans[1][phone_trans[0][l],phone_trans[0][p]])
    cand.append((j,tc))
  outpred.append(cand)
 maxlen=max((len(x) for x in outpred),default=0);predlist=np.full((len(states),maxlen),-1,dtype=np.int64);predcost=np.zeros((len(states),maxlen),dtype=np.float32)
 ii=0
 for i,(l,p,q,c) in enumerate(states):
  if not first[i]:continue
  for k,(j,tc) in enumerate(outpred[ii]):predlist[i,k]=j;predcost[i,k]=tc
  ii+=1
 pv=np.maximum(cm['var']*0.75-0.03,1e-5)+0.1
 return context_loop_prefix(Z,np.array(cls,dtype=np.int64),np.array(first,dtype=bool),np.array(last,dtype=bool),predlist,predcost,cm['mu'].astype(np.float32),(1/pv).astype(np.float32),np.log(pv).astype(np.float32),cm['weights'].astype(np.float32),float(phonepen),float(enter),1.0,0.0,1000000.0)

_COMPILE_CACHE={}
def compile_context_loop(cm,phone_trans,per=2):
 key=(id(cm),per)
 if key in _COMPILE_CACHE:return _COMPILE_CACHE[key]
 names=list(cm['names']);ni={k:i for i,k in enumerate(names)}
 grouped={}
 for n in names:
  if not n.startswith('L|'):continue
  base,ph=n.rsplit('#p',1);_,l,p=base.split('|',2);grouped.setdefault((l,p),[]).append((int(ph),n))
 states=[]
 for key2 in sorted(grouped):
  vals=sorted(grouped[key2]);l,p=key2
  if len(vals)<per:continue
  qs=sorted(set(int(round(x)) for x in np.linspace(0,len(vals)-1,per)))
  for q in qs:states.append((l,p,q,ni[vals[q][1]]))
 cls=[];first=[];last=[]
 for i,(l,p,q,c) in enumerate(states):
  same=[j for j,x in enumerate(states) if x[0]==l and x[1]==p]
  cls.append(c);first.append(i==min(same));last.append(i==max(same))
 last_by_phone={}
 for i,(l,p,q,c) in enumerate(states):
  if last[i]:last_by_phone.setdefault(p,[]).append(i)
 phone_index=phone_trans[0] if phone_trans is not None else {};phone_cost=phone_trans[1] if phone_trans is not None else None
 maxlen=max((len(v) for v in last_by_phone.values()),default=0)
 predlist=np.full((len(states),maxlen),-1,dtype=np.int64);predcost=np.zeros((len(states),maxlen),dtype=np.float32)
 for i,(l,p,q,c) in enumerate(states):
  if not first[i]:continue
  cand=last_by_phone.get(l,[])
  for k,j in enumerate(cand):
   tc=0.0
   pp=states[j][1]
   if phone_cost is not None and pp in phone_index and p in phone_index:tc=float(phone_cost[phone_index[pp],phone_index[p]])
   predlist[i,k]=j;predcost[i,k]=tc
 pv=np.maximum(cm['var']*0.75-0.03,1e-5)+0.1
 out=(np.array(cls,dtype=np.int64),np.array(first,dtype=bool),np.array(last,dtype=bool),predlist,predcost,cm['mu'].astype(np.float32),(1/pv).astype(np.float32),np.log(pv).astype(np.float32),cm['weights'].astype(np.float32))
 _COMPILE_CACHE[key]=out
 return out

def context_loop_fast(Z,compiled,phonepen=50.0,enter=0.0,costscale=1.0,restartpen=1000000.0,midstartpen=1000000.0):
 cls,first,last,predlist,predcost,mu,ivar,logn,w=compiled
 return context_loop_prefix(Z,cls,first,last,predlist,predcost,mu,ivar,logn,w,float(phonepen),float(enter),float(costscale),float(restartpen),float(midstartpen))

@njit(cache=True,parallel=True)
def context_state_costs(Z,cls,mu,ivar,logn,weights):
 # Precompute one emission cost per finite-state filler state and frame. Windows
 # overlap heavily during lattice verification, so this removes repeated 16-mixture
 # Gaussian evaluation from the sequential DP recurrence.
 T=len(Z);S=len(cls);out=np.empty((T,S),dtype=np.float32)
 for t in prange(T):
  for s in range(S):out[t,s]=cclasscost(Z[t],mu,ivar,logn,weights,cls[s])
 return out

@njit(cache=True)
def context_loop_prefix_cost(cost,first,last,predlist,predcost,phonepen,enter,costscale,restartpen,midstartpen):
 T=len(cost);S=len(first);INF=1e20
 prev=np.full(S,INF,dtype=np.float32);F=np.zeros(T,dtype=np.float32);inc=np.zeros(T,dtype=np.float32)
 for t in range(T):
  cur=np.full(S,INF,dtype=np.float32)
  for s in range(S):
   ec=cost[t,s]*costscale
   if t==0:
    if first[s]:cur[s]=enter+ec
    elif midstartpen<1e19:cur[s]=enter+midstartpen+ec
    continue
   v=prev[s]+ec
   if not first[s] and prev[s-1]+ec<v:v=prev[s-1]+ec
   if first[s]:
    best=restartpen+phonepen
    for q in range(predlist.shape[1]):
     pi=predlist[s,q]
     if pi<0:break
     tc=prev[pi]+phonepen+predcost[s,q]
     if tc<best:best=tc
    v2=best+ec
    if v2<v:v=v2
   cur[s]=v
  bestend=INF
  for q in range(S):
   if cur[q]<bestend:bestend=cur[q]
  F[t]=bestend
  inc[t]=bestend if t==0 else bestend-F[t-1]
  prev=cur
 return F,inc

def context_cost_matrix(Z,compiled):
 cls,first,last,predlist,predcost,mu,ivar,logn,w=compiled
 return context_state_costs(Z,cls,mu,ivar,logn,w)

def context_loop_fast_cost(cost,compiled,phonepen=50.0,enter=0.0,costscale=1.0,restartpen=1000000.0,midstartpen=1000000.0):
 cls,first,last,predlist,predcost,mu,ivar,logn,w=compiled
 return context_loop_prefix_cost(cost,first,last,predlist,predcost,float(phonepen),float(enter),float(costscale),float(restartpen),float(midstartpen))
