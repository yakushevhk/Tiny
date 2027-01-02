import sys,pickle,numpy as np,os
sys.path.insert(0,'/tmp')
import row_duration_scan_lib
import probe_boundback_scan as pb
import explicit_russian_g2p as rg2p
from test_canonical_posterior_trie import build_canonical_trie,posterior_trie_inputs
from scanword_duration_explicit_lib import robust_duration_cost_matrix

def align_word(row,pm,w,per,a,b,prior=2.0,edgescale=1.0):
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
 dp[0,0]=emi[emap[states[0]],a]*edgescale;oc[0,0]=1
 for tt in range(1,T):
  t=a+tt
  for si,s in enumerate(states):
   ec=emi[emap[s],t]
   if edgescale!=1.0 and (si<per or si>=len(states)-per):ec*=edgescale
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


def align_word_precomputed(row,pm,P,w,per,a,b,edgescale=1.0):
 # Same forced-alignment rule as align_word at prior=0, but uses the already
 # computed frame posterior matrix. This avoids recomputing the quadratic
 # posterior for every lattice arc; it changes performance only, not scoring.
 if w in pb.g['entries']:pp=pb.g['entries'][w]
 elif w in pb.g.get('allentries',{}):pp=pb.g['allentries'][w]
 else:pp=rg2p.variants(w)[0]
 entries={w:pp};lex=build_canonical_trie([w],entries,per=per)
 names=list(pm['names']);pi={p:i for i,p in enumerate(names)}
 by={}
 for n in names:
  if '#p' in n:
   c,q=n.rsplit('#p',1);by.setdefault(c,[]).append((int(q),n))
 inds=[];trie_nph=max(1,int(max(lex['phase']))+1)
 for st,p in enumerate(lex['center']):
  av=by.get(p,[])
  if av:
   maxq=max(x[0] for x in av);nph=trie_nph
   q=int(round((float(lex['phase'][st])/max(1,nph-1))*maxq))
   hit=min(av,key=lambda z:abs(z[0]-q))[1];inds.append(pi[hit])
  else:inds.append(-1)
 u=sorted(set(x for x in inds if x>=0));rem={x:i for i,x in enumerate(u)}
 emi=(-P[:,u]).astype(np.float32).T.copy();emap=np.array([rem.get(x,0) for x in inds],dtype=np.int64)
 maxr=48;phcost=np.zeros((lex['nstates'],maxr+1),dtype=np.float32)
 for si,p in enumerate(lex['center']):phcost[si]=robust_duration_cost_matrix([p],pb.g['durstats'],maxr,0.5)[0]
 phones=[str(p).casefold() for p in entries[w]]
 states=list(range(len(phones)*per))
 T=b-a+1;S=len(states);INF=1e9;dp=np.full((S,T),INF,dtype=np.float32);back=np.full((S,T),-1,dtype=np.int16);oc=np.zeros((S,T),dtype=np.int16)
 dp[0,0]=emi[emap[states[0]],a]*edgescale;oc[0,0]=1
 for tt in range(1,T):
  t=a+tt
  for si,s in enumerate(states):
   ec=emi[emap[s],t]
   if edgescale!=1.0 and (si<per or si>=len(states)-per):ec*=edgescale
   if dp[si,tt-1]<INF:
    v=dp[si,tt-1]+ec
    if v<dp[si,tt]:dp[si,tt]=v;back[si,tt]=si;oc[si,tt]=oc[si,tt-1]+1
   if si>0 and dp[si-1,tt-1]<INF:
    v=dp[si-1,tt-1]+ec
    if si%per==0:
     rr=min(oc[si-1,tt-1],maxr);v+=phcost[states[si-1],rr]
     occt=1
    else:occt=oc[si-1,tt-1]+1
    if v<dp[si,tt]:dp[si,tt]=v;back[si,tt]=si-1;oc[si,tt]=occt
 rr=min(oc[-1,-1],maxr);raw=dp[-1,-1]+phcost[states[-1],rr]
 counts=np.zeros(S,dtype=int);si=S-1;tt=T-1
 while tt>=0:
  counts[si]+=1
  ps=back[si,tt]
  if ps<0:break
  if ps!=si:si=ps
  tt-=1
 return raw,counts,phones



def _phase_hit(av,want):
 return min(av,key=lambda z:abs(z[0]-want))[1]

def exact_unit_names(phones,per,names,edgeexact=True,extleft=None,extright=None):
 # Deterministic pronunciation-context expansion used only for forced research
 # alignment: exact inside-word triphone when present, canonical phone/phase
 # backoff otherwise. Word-edge markers follow the extraction format.
 byexact={};bycanon={}
 for n in names:
  if '#p' not in n:continue
  base,q=n.rsplit('#p',1)
  try:q=int(q)
  except Exception:continue
  parts=base.split('|')
  if len(parts)==3:byexact.setdefault(base,[]).append((q,n))
  else:bycanon.setdefault(base.casefold(),[]).append((q,n))
 out=[]
 for pi,ph in enumerate(phones):
  left=('<w>' if extleft is None else extleft) if pi==0 else phones[pi-1]
  right=('</w>' if extright is None else extright) if pi==len(phones)-1 else phones[pi+1]
  exact=left+'|'+ph+'|'+right
  isedge=(pi==0 or pi==len(phones)-1)
  hasext=(pi==0 and extleft is not None) or (pi==len(phones)-1 and extright is not None)
  useexact=(not isedge) or edgeexact or hasext
  for q in range(per):
   if useexact and exact in byexact:
    av=byexact[exact];maxq=max(x[0] for x in av);want=int(round((q/max(1,per-1))*maxq)) if per>1 else 0
    out.append(_phase_hit(av,want))
   else:
    av=bycanon.get(ph,[])
    if av:
     maxq=max(x[0] for x in av);want=int(round((q/max(1,per-1))*maxq)) if per>1 else 0
     out.append(_phase_hit(av,want))
    else:out.append(None)
 return out

def align_word_precomputed_exact(row,pm,P,w,per,a,b,extleft=None,extright=None):
 # Exact-context counterpart of align_word_precomputed. Unlike the static
 # canonical trie, this is well-defined for a forced single-word hypothesis
 # because the complete pronunciation and therefore both phonetic neighbors
 # are known.
 if w in pb.g['entries']:pp=pb.g['entries'][w]
 elif w in pb.g.get('allentries',{}):pp=pb.g['allentries'][w]
 else:pp=rg2p.variants(w)[0]
 phones=[str(p).casefold() for p in pp]
 unitnames=exact_unit_names(phones,per,list(pm['names']),edgeexact=os.environ.get('EDGEEXACT','1')!='0',extleft=extleft,extright=extright)
 pi={p:i for i,p in enumerate(pm['names'])}
 inds=[pi.get(x,-1) if x else -1 for x in unitnames]
 states=list(range(len(phones)*per))
 maxr=48;phcost=np.zeros((len(states),maxr+1),dtype=np.float32)
 for si,p in enumerate(phones for _ in [0]):pass
 # Reconstruct per-state duration cost from the canonical center phone.
 statephones=[]
 for p in phones:
  for q in range(per):statephones.append(p)
 for si,p in enumerate(statephones):phcost[si]=robust_duration_cost_matrix([p],pb.g['durstats'],maxr,0.5)[0]
 T=b-a+1;S=len(states);INF=1e9;dp=np.full((S,T),INF,dtype=np.float32);back=np.full((S,T),-1,dtype=np.int16);oc=np.zeros((S,T),dtype=np.int16)
 valid=[x for x in inds if x>=0]
 if not valid:raise ValueError('no posterior classes')
 # missing classes are deliberately mapped to the first valid class only as a
 # last-resort backoff, matching the canonical diagnostic's existing behavior.
 remap={x:i for i,x in enumerate(sorted(set(valid)))}
 cols=np.array(sorted(set(valid)),dtype=np.int64)
 beta=float(os.environ.get('CTXBETA','0'))
 if beta!=0:
  # Context-normalized exact-triphone scoring. The acoustic baseline is the
  # marginalized center-phone/phase posterior across the complete exact model;
  # the exact context unit receives only a penalty when its posterior is poor
  # relative to other contexts of the same center unit. This avoids the
  # granularity penalty of a 4.6k-class exact posterior while still using
  # cross-word coarticulation evidence.
  cachekey=(id(pm),id(P),P.shape[0],P.shape[1])
  cache=align_word_precomputed_exact._ctxcache if hasattr(align_word_precomputed_exact,'_ctxcache') else {}
  if cache.get('key')!=cachekey:
   names=list(pm['names'])
   def ckey(nn):
    base,ph=nn.rsplit('#p',1);parts=base.split('|');cc=parts[1] if len(parts)==3 else base
    return cc+'#p'+ph
   keys=[ckey(str(x)) for x in names];cpos={}
   for key in keys:
    if key not in cpos:cpos[key]=len(cpos)
   fullgroup=np.array([cpos[x] for x in keys],dtype=np.int64)
   marg=np.full((len(P),len(cpos)),-1e9,dtype=np.float32)
   for j,g in enumerate(fullgroup):marg[:,g]=np.maximum(marg[:,g],P[:,j])
   cache={'key':cachekey,'marg':marg,'fullgroup':fullgroup}
   align_word_precomputed_exact._ctxcache=cache
  marg=cache['marg'];fullgroup=cache['fullgroup']
  cg=fullgroup[cols];pv=P[:,cols].astype(np.float32);ratio=pv-marg[:,cg]
  ecost=(-marg[:,cg]-beta*ratio).astype(np.float32)
  emi=ecost.T.copy()
 else:
  emi=(-P[:,cols]).astype(np.float32).T.copy()
 emap=np.array([remap.get(x,0) if x>=0 else 0 for x in inds],dtype=np.int64)
 dp[0,0]=emi[emap[0],a];oc[0,0]=1
 for tt in range(1,T):
  t=a+tt
  for si in range(S):
   ec=emi[emap[si],t]
   if dp[si,tt-1]<INF:
    v=dp[si,tt-1]+ec
    if v<dp[si,tt]:dp[si,tt]=v;back[si,tt]=si;oc[si,tt]=oc[si,tt-1]+1
   if si>0 and dp[si-1,tt-1]<INF:
    v=dp[si-1,tt-1]+ec
    if si%per==0:
     rr=min(oc[si-1,tt-1],maxr);v+=phcost[si-1,rr]
     occt=1
    else:occt=oc[si-1,tt-1]+1
    if v<dp[si,tt]:dp[si,tt]=v;back[si,tt]=si-1;oc[si,tt]=occt
 rr=min(oc[-1,-1],maxr);raw=dp[-1,-1]+phcost[S-1,rr]
 counts=np.zeros(S,dtype=int);si=S-1;tt=T-1
 while tt>=0:
  counts[si]+=1
  ps=back[si,tt]
  if ps<0:break
  if ps!=si:si=ps
  tt-=1
 return raw,counts,phones,unitnames


def main():
 row=row_duration_scan_lib.build_row(7,['что']);pm=pickle.load(open(os.environ.get('POST','/tmp/cont-phonephase-posterior-pca32-cw0.pkl'),'rb'))
 for per in [2,4]:
  print('PER',per)
  for w in ['это','сша','эта']:
   for a,b in [(537,569),(536,567),(539,567),(531,567)]:
    raw,fill,margin,counts,phones=align_word(row,pm,w,per,a,b)
    print(w,(a,b),'raw',round(float(raw),1),'margin',round(float(margin),1),'counts',counts.tolist(),'phones',phones)
if __name__=='__main__':main()
