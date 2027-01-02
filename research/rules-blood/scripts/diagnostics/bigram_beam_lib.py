# Exact finite-state bigram transition step for the flat continuous lexicon beam.
import numpy as np
from numba import njit

def decode_bigram(Z,lex,emi,fcost,uni,B,wip=20.0,fp=0.0,enter=0.0,exitp=0.0,lmscale=1.0,skip=1e30,emap=None,advpen=0.0):
 S=lex['nstates'];T=len(Z);V=len(uni);INF=1e30
 starts=lex['start'];ends=lex['end'];wid=lex['wid']
 startmask=np.zeros(S,dtype=bool);startmask[starts]=True
 endmask=np.zeros(S,dtype=bool);endmask[ends]=True;depth=lex.get('depth',np.zeros(S,dtype=np.int32))
 endidx=np.flatnonzero(endmask)
 word_end=np.zeros(S,dtype=np.int32)-1
 for wi,e in enumerate(ends):word_end[e]=wi
 prevp=np.full(S,INF,dtype=np.float32);fprev=0.0
 bp=np.zeros((T,S),dtype=np.uint8);fwill=np.zeros(T,dtype=np.uint8);spred=np.full((T,V),-3,dtype=np.int16)
 endprev=np.full(V,INF,dtype=np.float32)
 endnow=np.full((T,V),INF,dtype=np.float32);fhist=np.full(T,INF,dtype=np.float32)
 Bs=(B.astype(np.float32)*lmscale);unis=(uni.astype(np.float32)*lmscale)
 for t in range(T):
  ec=emi[:,t] if emap is None else emi[emap,t];newp=prevp+ec
  adv=np.roll(prevp,1)+ec+advpen;adv[startmask]=INF
  better=adv<newp;newp[better]=adv[better];bp[t,better]=1
  if skip<1e29:
   adv2=np.roll(prevp,2)+ec+skip+2.0*advpen;adv2[depth<2]=INF
   better2=adv2<newp;newp[better2]=adv2[better2];bp[t,better2]=3
  # exact bigram min-plus transition from every word-end identity, plus filler/start fallback.
  if t==0:
   trans=np.full(V,INF,dtype=np.float32);pred=np.full(V,-2,dtype=np.int16)
  else:
   mm=endprev[:,None]+Bs
   pred=np.argmin(mm,axis=0).astype(np.int16);trans=np.min(mm,axis=0).astype(np.float32)
   fb=fprev+exitp+unis
   use=fb<trans
   trans[use]=fb[use];pred[use]=-2
  stcost=trans+wip
  for wi,st in enumerate(starts):
   val=stcost[wi]+ec[st]
   if val<newp[st]:newp[st]=val;bp[t,st]=2
  spred[t]=pred
  # filler loop; entering filler after any word end
  fold=fprev;fc=float(fcost[t]+fp)
  ge=float(np.min(endprev)) if t>0 else INF
  if ge+enter<fold:fnew=ge+enter+fc;fwill[t]=1
  else:fnew=fold+fc;fwill[t]=0
  fprev=fnew;fhist[t]=fprev
  ev=newp[endidx];endprev=np.full(V,INF,dtype=np.float32)
  # word index is recoverable because flat end indices correspond to vocab order.
  for wi,e in enumerate(ends):endprev[wi]=newp[e]
  endnow[t]=endprev
  prevp=newp
 # final can be filler or any word end
 final=float(fprev);fs=1
 fw=int(np.argmin(endprev));fv=float(endprev[fw])
 if fv<final:final=fv;fs=0
 # backtrace using per-word start predecessor records
 events=[];margins=[];t=T-1;infiller=bool(fs);state=-1 if fs else int(ends[fw])
 while t>=0:
  if infiller:
   if fwill[t]==0 or t==0:
    t-=1;continue
   infiller=False
   if t<=0:break
   # We do not know which word entered filler without extra storage; use best end at previous frame.
   pw=int(np.argmin(endnow[t-1]));state=int(ends[pw]);t-=1
   continue
  w=int(wid[state]);endt=t;startt=t
  while t>=0:
   b=bp[t,state]
   if b==0:
    t-=1;continue
   if b==1:
    state-=1;t-=1
    if t<0:break
    continue
   if b==3:
    state-=2;t-=1
    if state<0 or t<0:break
    continue
   startt=t
   break
  if startt<0 or startt>=T:break
  events.append((w,startt,endt));vals=endnow[endt].copy();score=float(vals[w]);vals[w]=INF;comp=float(np.min(vals));comp=min(comp,float(fhist[endt]));margins.append(score-comp);pred=int(spred[startt,w]);t=startt-1
  if t<0:break
  if pred==-2:infiller=True
  elif pred>=0:state=int(ends[pred])
  else:break
 events.reverse();margins.reverse()
 return {'score':final,'events':events,'margins':margins,'endnow':endnow,'final_source':fs}


@njit(cache=True)
def make_boundary_costs(flux,ibpen):
 # Relative internal-onset cost. A word may legitimately start at a weak/vowel
 # onset, but if a much stronger spectral boundary appears inside its early
 # portion, the finite-state path probably started one word too early. This is
 # fundamentally different from an absolute word-start flux penalty.
 T=len(flux);out=np.zeros((T,T),dtype=np.float32)
 for st in range(T):
  a=max(0,st-2);b=min(T,st+3);startmax=0.0
  for q in range(a,b):
   if flux[q]>startmax:startmax=flux[q]
  maxend=min(T,st+100)
  for end in range(st+5,maxend):
   dur=end-st+1;look=max(6,int(0.45*dur));ua=st+3;ub=min(T,st+look+1)
   inside=0.0
   for q in range(ua,ub):
    if flux[q]>inside:inside=flux[q]
   excess=inside-startmax-10.0
   if excess>0.0:
    v=ibpen*min(2.0,excess/40.0);out[st,end]=v
 return out

def decode_sparse_bigram(Z,lex,emi,fcost,lm,wip=20.0,fp=0.0,enter=0.0,exitp=0.0,lmscale=1.0,skip=1e30,emap=None,advpen=0.0,framepen=0.0,durmin=None,durmax=None,durpen=0.0,durmean=None,durstd=None,startcost=None,boundarycost=None):
 # lm keys: edge_prev, edge_next, edge_cost, rowconst, up, alpha, unigram.
 S=lex['nstates'];T=len(Z);V=len(lm['unigram']);INF=1e30
 starts=lex['start'];ends=lex['end'];wid=lex['wid']
 # framepen may be scalar or per-vocabulary-word occupancy cost; expand it once
 # to pronunciation states so pseudo-phone and lexical duration controls differ.
 fpenstate=np.asarray(framepen,dtype=np.float32)[wid] if np.ndim(framepen)>0 else np.float32(framepen)
 startmask=np.zeros(S,dtype=bool);startmask[starts]=True;depth=lex.get('depth',np.zeros(S,dtype=np.int32))
 # Approximate explicit duration state: retain the word-start frame associated
 # with the best hypothesis reaching each pronunciation state. This is not a
 # full duration-augmented FST, but it prevents unbounded negative-emission
 # stretching without multiplying the beam by every possible duration.
 curstart=np.full(S,-1,dtype=np.int16)
 if durmin is None:durmin=np.zeros(len(lm['unigram']),dtype=np.float32)
 if durmax is None:durmax=np.full(len(lm['unigram']),1e6,dtype=np.float32)
 ep=lm['edge_prev'];en=lm['edge_next'];ecost=lm['edge_cost'];rowconst=lm['rowconst'];up=lm['up'];alpha=float(lm['alpha'])
 unis=lm['unigram']*lmscale
 prevp=np.full(S,INF,dtype=np.float32);fprev=0.0
 bp=np.zeros((T,S),dtype=np.uint8);fwill=np.zeros(T,dtype=np.uint8);spred=np.full((T,V),-3,dtype=np.int16)
 endprev=np.full(V,INF,dtype=np.float32);endnow=np.full((T,V),INF,dtype=np.float32);fhist=np.full(T,INF,dtype=np.float32)
 for t in range(T):
  ec=emi[:,t] if emap is None else emi[emap,t]
  # Lexical frames carry an explicit duration/occupancy penalty. Gaussian
  # emissions are often negative, so unconstrained repetition otherwise
  # rewards over-long words and shifts boundaries outward.
  eclex=ec+fpenstate
  newp=prevp+eclex
  oldstart=curstart.copy();newstart=oldstart.copy()
  adv=np.roll(prevp,1)+eclex+advpen;adv[startmask]=INF
  better=adv<newp;newp[better]=adv[better];bp[t,better]=1
  advstart=np.roll(oldstart,1);newstart[better]=advstart[better]
  if skip<1e29:
   adv2=np.roll(prevp,2)+eclex+skip+2.0*advpen;adv2[depth<2]=INF
   better2=adv2<newp;newp[better2]=adv2[better2];bp[t,better2]=3
   advstart2=np.roll(oldstart,2);newstart[better2]=advstart2[better2]
  if t==0:
   trans=np.full(V,INF,dtype=np.float32);pred=np.full(V,-2,dtype=np.int16)
  else:
   # Exact add-alpha bigram: unseen edges share one baseline; only observed
   # vocabulary-vocabulary edges need individual min-plus candidates.
   pc=endprev+lmscale*rowconst;pi=int(np.argmin(pc));base=float(pc[pi])
   trans=np.full(V,base,dtype=np.float32)-lmscale*float(np.log(alpha))-lmscale*np.log(up)
   pred=np.full(V,pi,dtype=np.int16)
   cand=endprev[ep]+lmscale*ecost
   better=cand<trans[en]
   trans[en[better]]=cand[better];pred[en[better]]=ep[better].astype(np.int16)
   fb=fprev+exitp+unis
   use=fb<trans
   trans[use]=fb[use];pred[use]=-2
  stcost=trans+wip
  scost=float(startcost[t]) if startcost is not None else 0.0
  for wi,st in enumerate(starts):
   val=stcost[wi]+eclex[st]+scost
   if val<newp[st]:newp[st]=val;bp[t,st]=2;newstart[st]=t
  spred[t]=pred
  fold=fprev;fc=float(fcost[t]+fp)
  ge=float(np.min(endprev)) if t>0 else INF
  if ge+enter<fold:fnew=ge+enter+fc;fwill[t]=1
  else:fnew=fold+fc;fwill[t]=0
  fprev=fnew;fhist[t]=fprev
  endraw=newp[ends]
  st=newstart[ends]
  dur=(t-st+1).astype(np.float32)
  over=np.maximum(0.0,dur-durmax);under=np.maximum(0.0,durmin-dur)
  endpen=durpen*(over+under)
  if durmean is not None:
   z=(dur-durmean)/np.maximum(durstd,1e-3)
   endpen=endpen+durpen*z*z
  if boundarycost is not None:
   for ei in range(len(ends)):
    if st[ei]>=0:endpen[ei]+=boundarycost[st[ei],t]
  endprev=endraw+endpen
  endprev[st<0]=INF
  endnow[t]=endprev;prevp=newp;curstart=newstart
 final=float(fprev);fs=1;fw=int(np.argmin(endprev));fv=float(endprev[fw])
 if fv<final:final=fv;fs=0
 events=[];margins=[];t=T-1;infiller=bool(fs);state=-1 if fs else int(ends[fw])
 while t>=0:
  if infiller:
   if fwill[t]==0 or t==0:t-=1;continue
   infiller=False
   if t<=0:break
   pw=int(np.argmin(endnow[t-1]));state=int(ends[pw]);t-=1;continue
  w=int(wid[state]);endt=t;startt=t
  while t>=0:
   b=bp[t,state]
   if b==0:t-=1;continue
   if b==1:
    state-=1;t-=1
    if t<0:break
    continue
   if b==3:
    state-=2;t-=1
    if state<0 or t<0:break
    continue
   startt=t;break
  if startt<0 or startt>=T:break
  events.append((w,startt,endt));vals=endnow[endt].copy();score=float(vals[w]);vals[w]=INF;comp=float(np.min(vals));comp=min(comp,float(fhist[endt]));margins.append(score-comp);pred=int(spred[startt,w]);t=startt-1
  if t<0:break
  if pred==-2:infiller=True
  elif pred>=0:state=int(ends[pred])
  else:break
 events.reverse();margins.reverse();return {'score':final,'events':events,'margins':margins,'endnow':endnow,'final_source':fs}
