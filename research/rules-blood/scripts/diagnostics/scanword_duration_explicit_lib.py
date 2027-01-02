# Explicit empirical phone-duration-aware scan DP.
# Unlike scanword_duration_lib, duration cost is inside the Viterbi state rather
# than a post hoc penalty. State (sequence-state, occupancy, frame) tracks the
# total occupancy of the current canonical phone across its two endpoint phases.
import numpy as np
from numba import njit

@njit(cache=True)
def scanword_lookup_duration_explicit(cost,seqpos,phonepos,fcs,durcost):
 T=len(fcs);m=len(seqpos);maxr=durcost.shape[1]-1;INF=1e20
 P=np.full((m,maxr+1,T),INF,dtype=np.float32)
 cp=np.zeros((m,maxr+1,T),dtype=np.uint8)
 cq=np.zeros((m,maxr+1,T),dtype=np.int16)
 pref=np.empty(T,dtype=np.float32);acc=0.0
 for t in range(T):acc+=fcs[t];pref[t]=acc
 fillsum=pref[T-1]
 closebest=np.full((m,T),INF,dtype=np.float32);closearg=np.zeros((m,T),dtype=np.int16)
 for t in range(T):
  # Start a word at the first sequence state after arbitrary leading filler.
  before=pref[t-1] if t>0 else 0.0
  ec=cost[t,seqpos[0]]
  P[0,1,t]=before+ec;cp[0,1,t]=3;cq[0,1,t]=-1
  if t>0:
   lim=min(m,t+1)
   for u in range(lim):
    ec=cost[t,seqpos[u]]
    rmax=min(maxr,t+1)
    # Self-loop within the same endpoint state.
    for r in range(2,rmax+1):
     v=P[u,r-1,t-1]+ec
     if v<P[u,r,t]:P[u,r,t]=v;cp[u,r,t]=0;cq[u,r,t]=r-1
    if u>0:
     same=phonepos[u]==phonepos[u-1]
     if same:
      # Moving to the next endpoint phase continues the same canonical phone.
      for r in range(2,rmax+1):
       v=P[u-1,r-1,t-1]+ec
       if v<P[u,r,t]:P[u,r,t]=v;cp[u,r,t]=1;cq[u,r,t]=r-1
     else:
      # Close the previous canonical phone at its best occupancy and begin a new one.
      v=closebest[u-1,t-1]+ec
      if v<P[u,1,t]:P[u,1,t]=v;cp[u,1,t]=2;cq[u,1,t]=closearg[u-1,t-1]
  # Closure minima for transitions at the next frame.
  for u in range(m):
   for r in range(1,maxr+1):
    v=P[u,r,t]+durcost[phonepos[u],r]
    if v<closebest[u,t]:closebest[u,t]=v;closearg[u,t]=r
 # Choose final phone occupancy/end frame, close it, and fill the remainder.
 besttotal=INF;bestend=T-1;bestrun=1
 for e in range(T):
  suffix=fillsum-pref[e]
  for r in range(1,maxr+1):
   v=P[m-1,r,e]+durcost[phonepos[m-1],r]+suffix
   if v<besttotal:besttotal=v;bestend=e;bestrun=r
 score=fillsum-besttotal
 # Backtrace the chosen acoustic interval and occupancy.
 nphone=0
 for u in range(m):
  if phonepos[u]+1>nphone:nphone=phonepos[u]+1
 dur=np.zeros(nphone,dtype=np.int16);pcost=np.zeros(nphone,dtype=np.float32);fcost=np.zeros(nphone,dtype=np.float32)
 u=m-1;r=bestrun;tt=bestend;start=0
 while tt>=0 and u>=0:
  ph=phonepos[u];dur[ph]+=1;pcost[ph]+=cost[tt,seqpos[u]];fcost[ph]+=fcs[tt]
  c=cp[u,r,tt]
  if c==3:
   start=tt;break
  if c==0:
   r-=1;tt-=1
  elif c==1:
   u-=1;r-=1;tt-=1
  elif c==2:
   q=cq[u,r,tt];u-=1;r=q;tt-=1
  else:
   break
  if u==0 and r==1 and tt>=0 and cp[u,r,tt]==3:
   # next loop will consume the start frame normally
   pass
  if tt<0 or r<1:break
 return score,start,bestend,dur,pcost,fcost

def duration_cost_matrix(phones,durstats,maxr=32,alpha=0.5):
 # phones are canonical symbolic pronunciations in sequence order. Empirical
 # counts are clipped at maxr; missing phones use a weak shared uniform-ish cost.
 out=np.zeros((len(phones),maxr+1),dtype=np.float32)
 for i,ph in enumerate(phones):
  st=durstats.get(ph) or durstats.get(str(ph).casefold())
  if st and st.get('values'):
   cnt=np.zeros(maxr+1,dtype=np.float64)
   for v in st['values']:
    iv=int(v)
    if iv>=1:cnt[min(iv,maxr)]+=1.0
   tot=cnt[1:].sum()
   for r in range(1,maxr+1):out[i,r]=-np.log((cnt[r]+alpha)/(tot+alpha*maxr))
  else:
   # Weak occupancy prior: cheap in the common 2-14 range, expensive outside.
   for r in range(1,maxr+1):out[i,r]=3.0+(0.15*max(0,r-14))+(0.5*max(0,2-r))
 return out


def robust_duration_cost_matrix(phones,durstats,maxr=32,coef=0.25):
 # Robust occupancy constraint using observed q10/q90 rather than raw histogram
 # counts. Histograms are contaminated by alignment/window artifacts (notably a
 # spike at 16 frames); within the central observed range cost is zero, while
 # stretching or compressing a phone receives a convex explicit cost.
 out=np.zeros((len(phones),maxr+1),dtype=np.float32)
 for i,ph in enumerate(phones):
  st=durstats.get(ph) or durstats.get(str(ph).casefold()) or {'q10':2.0,'q90':14.0}
  q10=max(1.0,float(st.get('q10',2.0)));q90=max(q10+1.0,float(st.get('q90',14.0)))
  scale=max(1.0,(q90-q10)*0.2)
  for r in range(1,maxr+1):
   over=max(0.0,float(r)-q90);under=max(0.0,q10-float(r))
   out[i,r]=coef*(over*over+under*under)/scale
 return out
