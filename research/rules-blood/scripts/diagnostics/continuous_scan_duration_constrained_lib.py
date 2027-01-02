# Fixed-start scan over a bounded word-duration range. One forward DP per start
# evaluates every end in [s+dmin-1,s+dmax-1], unlike free-end scan search.
import numpy as np
from numba import njit

@njit(cache=True)
def scan_from_start(cost,seqpos,phonepos,fcs,durcost,s,dmin,dmax):
 T=len(fcs);m=len(seqpos);maxr=durcost.shape[1]-1;INF=1e20
 endmax=min(T-1,s+dmax-1)
 P=np.full((m,maxr+1,endmax+1),INF,dtype=np.float32)
 closebest=np.full((m,endmax+1),INF,dtype=np.float32)
 closearg=np.zeros((m,endmax+1),dtype=np.int16)
 pref=np.empty(endmax+1,dtype=np.float32);acc=0.0
 for t in range(endmax+1):acc+=fcs[t];pref[t]=acc
 for t in range(s,endmax+1):
  if t==s:
   P[0,1,t]=cost[t,seqpos[0]]
  else:
   lim=min(m,t-s+1)
   for u in range(lim):
    ec=cost[t,seqpos[u]]
    rmax=min(maxr,t-s+1)
    for r in range(2,rmax+1):
     v=P[u,r-1,t-1]+ec
     if v<P[u,r,t]:P[u,r,t]=v
    if u>0:
     same=phonepos[u]==phonepos[u-1]
     if same:
      for r in range(2,rmax+1):
       v=P[u-1,r-1,t-1]+ec
       if v<P[u,r,t]:P[u,r,t]=v
     else:
      v=closebest[u-1,t-1]+ec
      if v<P[u,1,t]:P[u,1,t]=v
  for u in range(m):
   for r in range(1,maxr+1):
    v=P[u,r,t]+durcost[phonepos[u],r]
    if v<closebest[u,t]:closebest[u,t]=v;closearg[u,t]=r
 bestscore=-1e20;bestend=-1
 emin=s+dmin-1
 for e in range(emin,endmax+1):
  best=INF
  for r in range(1,maxr+1):
   v=P[m-1,r,e]+durcost[phonepos[m-1],r]
   if v<best:best=v
  fill=pref[e]-(pref[s-1] if s>0 else 0.0)
  sc=fill-best
  if sc>bestscore:bestscore=sc;bestend=e
 return bestscore,bestend

@njit(cache=True)
def scan_window_duration(cost,seqpos,phonepos,fcs,durcost,smin,smax,dmin,dmax):
 bestscore=-1e20;beststart=-1;bestend=-1
 for s in range(smin,smax+1):
  sc,e=scan_from_start(cost,seqpos,phonepos,fcs,durcost,s,dmin,dmax)
  if sc>bestscore:bestscore=sc;beststart=s;bestend=e
 return bestscore,beststart,bestend


@njit(cache=True)
def scan_all_duration(cost,seqpos,phonepos,fcs,durcost,dmin,dmax):
 T=len(fcs)
 scores=np.full(T,-1e20,dtype=np.float32)
 ends=np.full(T,-1,dtype=np.int16)
 smax=T-dmin-1
 for s in range(0,smax+1):
  sc,e=scan_from_start(cost,seqpos,phonepos,fcs,durcost,s,dmin,dmax)
  scores[s]=sc;ends[s]=e
 return scores,ends

@njit(cache=True)
def scan_all_duration_topk(cost,seqpos,phonepos,fcs,durcost,dmin,dmax,k):
 # Same fixed-start duration-constrained alignment as scan_all_duration, but retains
 # top-k alternative end frames per start. Independent best-end scanning discards
 # slightly worse boundaries that are needed for non-overlapping joint segmentation.
 T=len(fcs);m=len(seqpos);maxr=durcost.shape[1]-1;INF=1e20
 outsc=np.full((T,k),-1e20,dtype=np.float32)
 outend=np.full((T,k),-1,dtype=np.int16)
 pref=np.empty(T,dtype=np.float32);acc=0.0
 for i in range(T):acc+=fcs[i];pref[i]=acc
 smax=T-dmin-1
 for s in range(0,smax+1):
  endmax=min(T-1,s+dmax-1)
  P=np.full((m,maxr+1,endmax+1),INF,dtype=np.float32)
  closebest=np.full((m,endmax+1),INF,dtype=np.float32)
  for t in range(s,endmax+1):
   if t==s:P[0,1,t]=cost[t,seqpos[0]]
   else:
    lim=min(m,t-s+1)
    for u in range(lim):
     ec=cost[t,seqpos[u]]
     rmax=min(maxr,t-s+1)
     for r in range(2,rmax+1):
      v=P[u,r-1,t-1]+ec
      if v<P[u,r,t]:P[u,r,t]=v
     if u>0:
      same=phonepos[u]==phonepos[u-1]
      if same:
       for r in range(2,rmax+1):
        v=P[u-1,r-1,t-1]+ec
        if v<P[u,r,t]:P[u,r,t]=v
      else:
       v=closebest[u-1,t-1]+ec
       if v<P[u,1,t]:P[u,1,t]=v
   for u in range(m):
    cb=INF
    for r in range(1,maxr+1):
     v=P[u,r,t]+durcost[phonepos[u],r]
     if v<cb:cb=v
    closebest[u,t]=cb
  emin=s+dmin-1
  # plain numeric buffers because numba reflected lists are fragile here
  tmpSc=np.full(endmax+1,-1e20,dtype=np.float32)
  for e in range(emin,endmax+1):
   best=INF
   for r in range(1,maxr+1):
    v=P[m-1,r,e]+durcost[phonepos[m-1],r]
    if v<best:best=v
   fill=pref[e]-(pref[s-1] if s>0 else 0.0)
   tmpSc[e]=fill-best
  used=np.zeros(endmax+1,dtype=np.uint8)
  for z in range(k):
   bv=-1e20;be=-1
   for e in range(emin,endmax+1):
    if used[e]==0 and tmpSc[e]>bv:bv=tmpSc[e];be=e
   if be<0:break
   outsc[s,z]=bv;outend[s,z]=be
   for e in range(max(emin,be-2),min(endmax,be+2)+1):used[e]=1
 return outsc,outend
