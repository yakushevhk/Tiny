# Explicit overlap-consistent triphone-loop unknown-speech background.
# States are observed teacher-derived continuous-speech triphone phases. A transition
# (l,c,r) -> (c,r,r2) is allowed only when the successor triphone exists, so the
# right context predicted by the predecessor is exactly the next center phone.
import numpy as np
from numba import njit,prange

@njit(cache=True)
def triclasscost(x,mu,ivar,logn,weights,k):
 best=1e30
 for q in range(mu.shape[1]):
  d=x-mu[k,q];c=np.sum(logn[k,q]+d*d*ivar[k,q]);sc=weights[k,q]-0.5*c
  if -sc<best:best=-sc
 return best

@njit(cache=True,parallel=True)
def tri_state_costs(Z,cls,mu,ivar,logn,weights):
 T=len(Z);S=len(cls);out=np.empty((T,S),dtype=np.float32)
 for t in prange(T):
  for s in range(S):out[t,s]=triclasscost(Z[t],mu,ivar,logn,weights,cls[s])
 return out

@njit(cache=True)
def tri_loop_prefix_cost(cost,first,last,predlist,predcost,phonepen,enter,costscale,restartpen,midstartpen):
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

def compile_triphone_loop(model,phone_trans,per=2,include_boundary=True):
 names=list(model['names']);ni={k:i for i,k in enumerate(names)};grouped={}
 for n in names:
  if n.startswith(('L|','R|')):continue
  if '|' not in n or '#p' not in n:continue
  base,ph=n.rsplit('#p',1);parts=base.split('|')
  if len(parts)!=3:continue
  l,c,r=parts
  if not include_boundary and (l.startswith('<') or r.startswith('<')):continue
  grouped.setdefault((l,c,r),[]).append((int(ph),n))
 states=[]
 for key in sorted(grouped):
  vals=sorted(grouped[key]);l,c,r=key
  if len(vals)<per:continue
  qs=sorted(set(int(round(x)) for x in np.linspace(0,len(vals)-1,per)))
  for q in qs:states.append((l,c,r,q,ni[vals[q][1]]))
 cls=[];first=[];last=[];last_by={}
 for i,(l,c,r,q,cl) in enumerate(states):
  same=[j for j,x in enumerate(states) if x[:3]==(l,c,r)]
  fi=i==min(same);li=i==max(same);cls.append(cl);first.append(fi);last.append(li)
  if li:last_by.setdefault((c,r),[]).append(i)
 phone_index=phone_trans[0] if phone_trans is not None else {};phone_cost=phone_trans[1] if phone_trans is not None else None
 maxlen=max((len(v) for v in last_by.values()),default=0)
 predlist=np.full((len(states),maxlen),-1,dtype=np.int64);predcost=np.zeros((len(states),maxlen),dtype=np.float32)
 for i,(l,c,r,q,cl) in enumerate(states):
  if not first[i]:continue
  # predecessor must end phone l and must have predicted current phone c as its right context
  cand=last_by.get((l,c),[])
  for k,j in enumerate(cand):
   tc=0.0
   if phone_cost is not None and l in phone_index and c in phone_index:tc=float(phone_cost[phone_index[l],phone_index[c]])
   predlist[i,k]=j;predcost[i,k]=tc
 pv=np.maximum(model['var']*0.75-0.03,1e-5)+0.1
 arrays=(model['mu'].astype(np.float32),(1/pv).astype(np.float32),np.log(pv).astype(np.float32),model['weights'].astype(np.float32))
 return {'states':states,'cls':np.array(cls,dtype=np.int64),'first':np.array(first,dtype=bool),'last':np.array(last,dtype=bool),'predlist':predlist,'predcost':predcost,'arrays':arrays}

def tri_cost_matrix(Z,compiled):
 mu,ivar,logn,w=compiled['arrays']
 return tri_state_costs(Z,compiled['cls'],mu,ivar,logn,w)

def tri_loop_fast_cost(cost,compiled,phonepen=20.0,enter=0.0,costscale=1.0,restartpen=1000000.0,midstartpen=1000000.0):
 return tri_loop_prefix_cost(cost,compiled['first'],compiled['last'],compiled['predlist'],compiled['predcost'],float(phonepen),float(enter),float(costscale),float(restartpen),float(midstartpen))
