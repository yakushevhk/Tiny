import sys,pickle,numpy as np,os
sys.path.insert(0,'/tmp')
import row_duration_scan_lib
import probe_boundback_scan as pb
import explicit_russian_g2p as rg2p
from test_canonical_posterior_trie import build_canonical_trie,posterior_trie_inputs
from scanword_duration_explicit_lib import robust_duration_cost_matrix

def align_word(row,pm,w,per,a,b,prior=2.0):
 if w in pb.g['entries']:pp=pb.g['entries'][w]
 elif w in pb.g.get('allentries',{}):pp=pb.g['allentries'][w]
 else:pp=rg2p.variants(w)[0]
 entries={w:pp};lex=build_canonical_trie([w],entries,per=per)
 emi,emap,free,P,ww=posterior_trie_inputs(row['Z'],lex,pm,prior,True)
 maxr=48;phcost=np.zeros((lex['nstates'],maxr+1),dtype=np.float32)
 for si,p in enumerate(lex['center']):phcost[si]=robust_duration_cost_matrix([p],pb.g['durstats'],maxr,0.5)[0]
 phones=[str(p).casefold() for p in entries[w]]
 # traverse insertion trie nodes by cumulative pronunciation
 states=[];nodepath=[]
 # noderanges keys are numeric but no pronunciation map exposed; reconstruct insertion order by matching node centers/depth tree via parent unavailable.
 # Since single-word trie is a chain, states are already sequential groups of per.
 states=list(range(len(phones)*per))
 T=b-a+1;S=len(states);INF=1e9;dp=np.full((S,T),INF,dtype=np.float32);back=np.full((S,T),-1,dtype=np.int16);oc=np.zeros((S,T),dtype=np.int16)
 dp[0,0]=emi[emap[states[0]],a];oc[0,0]=1
 for tt in range(1,T):
  t=a+tt
  for si,s in enumerate(states):
   ec=emi[emap[s],t]
   if dp[si,tt-1]<INF:
    v=dp[si,tt-1]+ec
    if v<dp[si,tt]:dp[si,tt]=v;back[si,tt]=si;oc[si,tt]=oc[si,tt-1]+1
   if si>0 and dp[si-1,tt-1]<INF:
    v=dp[si-1,tt-1]+ec
    # close phone when crossing first phase of next phone (depth boundary)
    if si%per==0:
     rr=min(oc[si-1,tt-1],maxr);v+=phcost[states[si-1],rr]
     occt=1
    else:occt=oc[si-1,tt-1]+1
    if v<dp[si,tt]:dp[si,tt]=v;back[si,tt]=si-1;oc[si,tt]=occt
 rr=min(oc[-1,-1],maxr);raw=dp[-1,-1]+phcost[states[-1],rr]
 fill=sum(free[a:b+1])
 # reconstruct state occupancy durations
 durs=[];si=S-1;tt=T-1
 while tt>=0 and si>=0:
  ps=back[si,tt]
  if ps==si:
   t0=tt
   while tt>=0 and back[si,tt]==si:tt-=1
   durs.append((si,tt+1,t0))
   # after loop tt is transition source frame
  else:
   si=ps;tt=tt-1
 # simplify occupancy counts per state
 counts=np.zeros(S,dtype=int);si=S-1;tt=T-1
 path=[]
 while tt>=0:
  path.append((si,tt));counts[si]+=1
  ps=back[si,tt]
  if ps<0:break
  if ps!=si:si=ps
  tt-=1
 return raw,fill,fill-raw-5,counts,phones

def main():
 row=row_duration_scan_lib.build_row(7,['что']);pm=pickle.load(open(os.environ.get('POST','/tmp/cont-phonephase-posterior-pca32-cw0.pkl'),'rb'))
 for per in [2,4]:
  print('PER',per)
  for w in ['это','сша','эта']:
   for a,b in [(537,569),(536,567),(539,567),(531,567)]:
    raw,fill,margin,counts,phones=align_word(row,pm,w,per,a,b)
    print(w,(a,b),'raw',round(float(raw),1),'margin',round(float(margin),1),'counts',counts.tolist(),'phones',phones)
if __name__=='__main__':main()
