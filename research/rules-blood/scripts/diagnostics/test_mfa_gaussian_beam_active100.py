# Measure active-state and unique-emission-class counts for time-synchronous beam pruning.
exec(open('/tmp/test_mfa_gaussian_beam_isolated100.py').read().split('for beam in [25,50,100,200,500,10000]:')[0].replace('@njit(cache=True)','@njit').replace('@njit(parallel=True,cache=True)','@njit(parallel=True)'))
from numba import njit,prange
import time
@njit(cache=True)
def beamone_count(C,seqids,starts,slens,owner,last,beam,nclass):
 T=len(C);S=len(seqids);INF=1e20
 prev=np.full(S,INF);cur=np.full(S,INF)
 needed=np.zeros(nclass,dtype=np.uint8)
 active=np.zeros(S,dtype=np.uint8)
 for w in range(len(slens)):
  h=starts[w];prev[h]=C[0,seqids[h]];active[h]=1;needed[seqids[h]]=1
 sumact=float(np.sum(active));sumneed=float(np.sum(needed));frames=1.0
 for t in range(1,T):
  for i in range(S):cur[i]=INF
  for i in range(nclass):needed[i]=0
  # classes actually needed to propagate previous active hypotheses.
  for h in range(S):
   if active[h]:
    needed[seqids[h]]=1
    w=owner[h]
    if h+1<starts[w]+slens[w]:needed[seqids[h+1]]=1
  for h in range(S):
   v=prev[h]+C[t,seqids[h]]
   if v<cur[h]:cur[h]=v
   w=owner[h]
   if h>starts[w]:
    v=prev[h-1]+C[t,seqids[h]]
    if v<cur[h]:cur[h]=v
  for i in range(S):active[i]=0
  if beam<S:
   ids=np.argsort(cur);keep=np.zeros(S,dtype=np.uint8)
   for z in range(beam):
    if cur[ids[z]]<INF:keep[ids[z]]=1
   for h in range(S):
    if keep[h]==0:cur[h]=INF
  nact=0
  for h in range(S):
   if cur[h]<INF:active[h]=1;nact+=1
   prev[h]=cur[h]
  sumact+=nact;sumneed+=np.sum(needed);frames+=1
 return sumact/frames,sumneed/frames
@njit(parallel=True,cache=True)
def evalcounts(Zs,Zl,seqids,starts,slens,owner,last,mu,ivar,logn,weights,beam):
 out=np.empty((len(Zl),2))
 for ii in prange(len(Zl)):
  C=costrow(Zs[ii,:Zl[ii]],mu,ivar,logn,weights)
  out[ii]=beamone_count(C,seqids,starts,slens,owner,last,beam,mu.shape[0])
 return out
for beam in [100,200,500]:
 t=time.time();A=evalcounts(Zs,Zl,seqids,starts,slens,owner,last,mu,ivar,logn,weights,beam);print('beam active',beam,'states mean/p90/max',A[:,0].mean(),np.quantile(A[:,0],.9),A[:,0].max(),'unique-classes mean/p90/max',A[:,1].mean(),np.quantile(A[:,1],.9),A[:,1].max(),'sec',time.time()-t,flush=True)
