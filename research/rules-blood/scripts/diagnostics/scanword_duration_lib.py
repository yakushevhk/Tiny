import numpy as np
from numba import njit

@njit(cache=True)
def scanword_lookup_trace_dur(cost,seqpos,phonepos,fcs,nphone):
 # scanword_lookup_trace plus exact backtraced per-phone occupancy counts.
 # These counts expose the stretching/compression hidden inside the segmental DP;
 # they are diagnostics/inputs for explicit duration rules, not a neural model.
 T=len(fcs);m=len(seqpos);INF=1e20
 f0=np.empty(T);P=np.full((m,T),INF);f1=np.full(T,INF)
 cp=np.zeros((m,T),dtype=np.uint8);cf=np.zeros(T,dtype=np.uint8)
 f0[0]=fcs[0];P[0,0]=cost[0,seqpos[0]];cp[0,0]=2
 fillsum=fcs[0]
 for t in range(1,T):
  fillsum+=fcs[t];f0[t]=f0[t-1]+fcs[t]
  ec=cost[t,seqpos[0]]
  if f0[t-1]<P[0,t-1]:P[0,t]=f0[t-1]+ec;cp[0,t]=2
  else:P[0,t]=P[0,t-1]+ec;cp[0,t]=0
  lim=min(m,t+1)
  for u in range(1,lim):
   ec=cost[t,seqpos[u]]
   if P[u-1,t-1]<P[u,t-1]:P[u,t]=P[u-1,t-1]+ec;cp[u,t]=1
   else:P[u,t]=P[u,t-1]+ec;cp[u,t]=0
  a=f1[t-1];b=P[m-1,t-1]
  if b<a:f1[t]=b+fcs[t];cf[t]=1
  else:f1[t]=a+fcs[t];cf[t]=0
 usefill=f1[T-1]<P[m-1,T-1]
 best=min(P[m-1,T-1],f1[T-1]);end=T-1
 if usefill:
  tt=T-1
  while tt>0 and cf[tt]==0:tt-=1
  end=max(0,tt-1)
 u=m-1;tt=end;start=0;ok=True;dur=np.zeros(nphone,dtype=np.int16)
 while tt>=0:
  c=cp[u,tt]
  if u<m and tt<=end:dur[phonepos[u]]+=1
  if c==2:
   start=tt;break
  if c==0:tt-=1
  elif c==1:
   u-=1;tt-=1
  else:
   ok=False;break
  if tt<0:
   ok=False;break
  if u==0 and tt==0:
   start=0;break
 if not ok:start=0
 return fillsum-best,start,end,dur
