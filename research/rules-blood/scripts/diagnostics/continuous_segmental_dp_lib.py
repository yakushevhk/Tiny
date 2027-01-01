# Segmental max-plus DP over duration-constrained word arcs.
# Rewards are filler-normalized acoustic margins; LM/WIP terms are positive costs subtracted.
import numpy as np
from numba import njit

@njit(cache=True)
def segmental_dp(arcscore,arcstart,trans,unicost,wip,lms):
 T,V=arcscore.shape;NEG=-1e20
 endbest=np.full((T,V),NEG,dtype=np.float32)
 bestup=np.full((T,V),NEG,dtype=np.float32)
 uptime=np.full((T,V),-1,dtype=np.int16)
 pred=np.full((T,V),-3,dtype=np.int16)
 predtime=np.full((T,V),-1,dtype=np.int16)
 astart=np.full((T,V),-1,dtype=np.int16)
 for t in range(T):
  for w in range(V):
   sc=arcscore[t,w]
   if sc<=-1e19:continue
   s=int(arcstart[t,w])
   if s<0 or s>t:continue
   best=sc-wip-lms*unicost[w]
   bp=-2;bt=-1
   if s>0:
    q=s-1
    for p in range(V):
     base=bestup[q,p]
     if base<=-1e19:continue
     val=base+sc-wip-lms*trans[p,w]
     if val>best:
      best=val;bp=p;bt=int(uptime[q,p])
   endbest[t,w]=best;pred[t,w]=bp;predtime[t,w]=bt;astart[t,w]=s
  for w in range(V):
   if t==0:
    bestup[t,w]=endbest[t,w]
    uptime[t,w]=t if endbest[t,w]>-1e19 else -1
   else:
    if endbest[t,w]>=bestup[t-1,w]:
     bestup[t,w]=endbest[t,w];uptime[t,w]=t
    else:
     bestup[t,w]=bestup[t-1,w];uptime[t,w]=uptime[t-1,w]
 bw=0;bv=NEG
 for w in range(V):
  if bestup[T-1,w]>bv:bv=bestup[T-1,w];bw=w
 path=[];t=int(uptime[T-1,bw]);w=bw
 steps=0
 while t>=0 and w>=0 and steps<T+V:
  s=int(astart[t,w]);p=int(pred[t,w]);pt=int(predtime[t,w])
  path.append((w,s,t,float(endbest[t,w])))
  if p==-2:break
  if p<0 or pt<0:break
  t=pt;w=p;steps+=1
 path.reverse()
 return bv,path,endbest,bestup

def build_lm_arrays(words,lm):
 import math,numpy as np
 lv=[str(x) for x in lm['vocab']];ix={w:i for i,w in enumerate(lv)};V=len(words)
 uni=np.full(V,15.0,dtype=np.float32);trans=np.full((V,V),18.0,dtype=np.float32)
 alpha=float(lm['alpha'])
 edge={}
 for p,n,c in zip(lm['edge_prev'],lm['edge_next'],lm['edge_cost']):edge[(int(p),int(n))]=float(c)
 for a,wa in enumerate(words):
  ia=ix.get(wa)
  for b,wb in enumerate(words):
   ib=ix.get(wb)
   if ib is not None:uni[b]=float(lm['unigram'][ib])
   if ia is not None and ib is not None:
    trans[a,b]=edge.get((ia,ib),float(lm['rowconst'][ia]-math.log(alpha)-math.log(lm['up'][ib])))
 return trans.astype(np.float32),uni.astype(np.float32)

def arcs_from_scans(words,scanmap,T):
 V=len(words);arcscore=np.full((T,V),-1e20,dtype=np.float32);arcstart=np.full((T,V),-1,dtype=np.int16)
 for wi,w in enumerate(words):
  z=scanmap.get(w)
  if z is None or 'scores' not in z:continue
  sc=z['scores'];en=z['ends']
  for s in range(min(len(sc),T)):
   if not np.isfinite(sc[s]) or sc[s]<=-1e10:continue
   e=int(en[s])
   if e<0 or e>=T:continue
   if sc[s]>arcscore[e,wi]:arcscore[e,wi]=sc[s];arcstart[e,wi]=s
 return arcscore,arcstart

@njit(cache=True)
def segmental_dp_k(arcscore,arcstart,trans,unicost,wip,lms):
 # arcscore/arcstart: end-frame x word x alternative-rank. Backtracking stores the
 # winning start directly, so alternative identity is not needed.
 T,V,K=arcscore.shape;NEG=-1e20
 endbest=np.full((T,V),NEG,dtype=np.float32)
 bestup=np.full((T,V),NEG,dtype=np.float32)
 uptime=np.full((T,V),-1,dtype=np.int16)
 pred=np.full((T,V),-3,dtype=np.int16)
 predtime=np.full((T,V),-1,dtype=np.int16)
 astart=np.full((T,V),-1,dtype=np.int16)
 for t in range(T):
  for w in range(V):
   for z in range(K):
    sc=arcscore[t,w,z]
    if sc<=-1e19:continue
    s=int(arcstart[t,w,z])
    if s<0 or s>t:continue
    best=sc-wip-lms*unicost[w]
    bp=-2;bt=-1
    if s>0:
     q=s-1
     for p in range(V):
      base=bestup[q,p]
      if base<=-1e19:continue
      val=base+sc-wip-lms*trans[p,w]
      if val>best:
       best=val;bp=p;bt=int(uptime[q,p])
    if best>endbest[t,w]:
     endbest[t,w]=best;pred[t,w]=bp;predtime[t,w]=bt;astart[t,w]=s
  for w in range(V):
   if t==0:
    bestup[t,w]=endbest[t,w]
    uptime[t,w]=t if endbest[t,w]>-1e19 else -1
   else:
    if endbest[t,w]>=bestup[t-1,w]:
     bestup[t,w]=endbest[t,w];uptime[t,w]=t
    else:
     bestup[t,w]=bestup[t-1,w];uptime[t,w]=uptime[t-1,w]
 bw=0;bv=NEG
 for w in range(V):
  if bestup[T-1,w]>bv:bv=bestup[T-1,w];bw=w
 path=[];t=int(uptime[T-1,bw]);w=bw
 steps=0
 while t>=0 and w>=0 and steps<T+V:
  s=int(astart[t,w]);p=int(pred[t,w]);pt=int(predtime[t,w])
  path.append((w,s,t,float(endbest[t,w])))
  if p==-2:break
  if p<0 or pt<0:break
  t=pt;w=p;steps+=1
 path.reverse()
 return bv,path,endbest,bestup

def arcs_from_topk(words,scanmap,T):
 V=len(words)
 # infer K from first usable entry
 K=1
 for w in words:
  z=scanmap.get(w)
  if z and 'topscores' in z:K=z['topscores'].shape[1];break
 arcscore=np.full((T,V,K),-1e20,dtype=np.float32);arcstart=np.full((T,V,K),-1,dtype=np.int16)
 for wi,w in enumerate(words):
  z=scanmap.get(w)
  if z is None:continue
  if 'topscores' in z:
   ts=z['topscores'];te=z['topends'];kk=ts.shape[1]
   for s in range(min(ts.shape[0],T)):
    for zpos in range(kk):
     sc=ts[s,zpos];e=int(te[s,zpos])
     if not np.isfinite(sc) or sc<=-1e10 or e<0 or e>=T:continue
     # alternatives with the same end/start are not useful; keep the better one
     placed=False
     for outz in range(K):
      if sc>arcscore[e,wi,outz]:
       for q in range(K-1,outz,-1):
        arcscore[e,wi,q]=arcscore[e,wi,q-1];arcstart[e,wi,q]=arcstart[e,wi,q-1]
       arcscore[e,wi,outz]=sc;arcstart[e,wi,outz]=s;placed=True;break
  elif 'scores' in z:
   sc=z['scores'];en=z['ends']
   for s in range(min(len(sc),T)):
    if not np.isfinite(sc[s]) or sc[s]<=-1e10:continue
    e=int(en[s])
    if e<0 or e>=T:continue
    if sc[s]>arcscore[e,wi,0]:arcscore[e,wi,0]=sc[s];arcstart[e,wi,0]=s
 return arcscore,arcstart

@njit(cache=True)
def segmental_dp_k_gap(arcscore,arcstart,trans,unicost,wip,lms,maxgap,gapcost):
 # Exact-end segmental DP with explicit bounded inter-word gaps. The older
 # recurrence required predecessor end == start-1; real continuous Russian has
 # short blank/coarticulatory gaps, so correct chains were impossible even when
 # every correct arc was present. Only exact predecessor end frames are joined;
 # overlaps remain forbidden and gaps are bounded/penalized.
 T,V,K=arcscore.shape;NEG=-1e20
 endbest=np.full((T,V),NEG,dtype=np.float32)
 bestup=np.full((T,V),NEG,dtype=np.float32)
 uptime=np.full((T,V),-1,dtype=np.int16)
 pred=np.full((T,V),-3,dtype=np.int16)
 predtime=np.full((T,V),-1,dtype=np.int16)
 astart=np.full((T,V),-1,dtype=np.int16)
 for t in range(T):
  for w in range(V):
   for z in range(K):
    sc=arcscore[t,w,z]
    if sc<=-1e19:continue
    s=int(arcstart[t,w,z])
    if s<0 or s>t:continue
    best=sc-wip-lms*unicost[w]
    bp=-2;bt=-1
    if s>0:
     q0=max(0,s-maxgap-1);q1=s-1
     for q in range(q0,q1+1):
      gp=(s-1-q)*gapcost
      for p in range(V):
       base=endbest[q,p]
       if base<=-1e19:continue
       val=base+sc-wip-gp-lms*trans[p,w]
       if val>best:
        best=val;bp=p;bt=q
    if best>endbest[t,w]:
     endbest[t,w]=best;pred[t,w]=bp;predtime[t,w]=bt;astart[t,w]=s
  for w in range(V):
   if t==0:
    bestup[t,w]=endbest[t,w]
    uptime[t,w]=t if endbest[t,w]>-1e19 else -1
   else:
    if endbest[t,w]>=bestup[t-1,w]:
     bestup[t,w]=endbest[t,w];uptime[t,w]=t
    else:
     bestup[t,w]=bestup[t-1,w];uptime[t,w]=uptime[t-1,w]
 bw=0;bv=NEG
 for w in range(V):
  if bestup[T-1,w]>bv:bv=bestup[T-1,w];bw=w
 path=[];t=int(uptime[T-1,bw]);w=bw
 steps=0
 while t>=0 and w>=0 and steps<T+V:
  s=int(astart[t,w]);p=int(pred[t,w]);pt=int(predtime[t,w])
  path.append((w,s,t,float(endbest[t,w])))
  if p==-2:break
  if p<0 or pt<0:break
  t=pt;w=p;steps+=1
 path.reverse()
 return bv,path,endbest,bestup
