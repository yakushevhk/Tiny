import sys,os,numpy as np,pickle
sys.path.insert(0,'/tmp');os.environ.setdefault('BOUNDBACK','1');os.environ.setdefault('FORCEBACKOFF','exact')
from row_duration_scan_lib import build_row,word_scan_inputs
from numba import njit

@njit(cache=True)
def fixed_align(cost,seqpos,phonepos,fcs,durcost,s,e):
 m=len(seqpos);maxr=durcost.shape[1]-1;INF=1e20
 P=np.full((m,maxr+1),INF,dtype=np.float32)
 close=np.full(m,INF,dtype=np.float32)
 for t in range(s,e+1):
  NP=np.full((m,maxr+1),INF,dtype=np.float32)
  lim=min(m,t-s+1)
  for u in range(lim):
   ec=cost[t,seqpos[u]]
   if t==s and u==0:NP[u,1]=ec
   elif t>s:
    # same state self
    for r in range(2,maxr+1):
     v=P[u,r-1]+ec
     if v<NP[u,r]:NP[u,r]=v
    if u>0:
     if phonepos[u]==phonepos[u-1]:
      for r in range(2,maxr+1):
       v=P[u-1,r-1]+ec
       if v<NP[u,r]:NP[u,r]=v
     else:
      # close previous phone
      cb=INF
      for r in range(1,maxr+1):
       vv=P[u-1,r]+durcost[phonepos[u-1],r]
       if vv<cb:cb=vv
      v=cb+ec
      if v<NP[u,1]:NP[u,1]=v
  P=NP
 best=INF
 for r in range(1,maxr+1):
  v=P[m-1,r]+durcost[phonepos[m-1],r]
  if v<best:best=v
 fill=sum(fcs[s:e+1])
 return fill-best,best,fill

def cmp(row,words,intervals):
 for label,w,s,e in intervals:
  if w not in row['entries']:print(label,w,'noentry');continue
  print('\nAT',label,w,s,e)
  for q in words:
   if q not in row['entries']:continue
   cc,seq,pp,ff,dm=word_scan_inputs(row,q)
   sc,bc,fc=fixed_align(cc,seq,pp,ff,dm,s,e)
   print(q,round(float(sc),2),'raw',round(float(bc),2),'fill',round(float(fc),2))

if __name__=='__main__':
 words=['тысячи','мили','вели','что','подходы','солнца','мандата','прибытии','грибы','вокруг','солнца']
 row=build_row(0,words)
 cmp(row,words,[('ref','тысячи',27,75),('event','мили',50,93),('ref','что',331,347),('event','подходы',302,347),('ref','солнца',555,619),('event','мандата',525,595),('event','прибытии',596,691)])
