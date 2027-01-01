# Explicit pronunciation-prefix-trie beam research prototype.
# States are left-context/phone-backoff Gaussian phases shared across words. Lexical
# identity and LM/word-insertion cost are applied only at terminal nodes, which is
# the correct finite-state place for word-dependent costs in a shared-prefix trie.
import numpy as np,os,pickle
from numba import njit

def build_trie_lexicon(vocab,entries,model,pmf,per=2):
 ni={k:i for i,k in enumerate(model['names'])};nph=model['nphases'];pnames=pmf['names'];pni={k:i for i,k in enumerate(pnames)}
 # node tuple path -> id; node 0 is root and has no acoustic state
 nodes={():0};phone=[''];left=[''];parent=[-1];depthd=[0];terminal=[[]];wi_by={w:i for i,w in enumerate(vocab)}
 for w in vocab:
  if w not in entries or w.startswith('<ph_'):continue
  pp=[str(p).casefold() for p in entries[w]]
  if not pp:continue
  path=[]
  for u,p in enumerate(pp):
   path.append(p);tup=tuple(path)
   if tup not in nodes:
    nodes[tup]=len(nodes);l='<w>' if u==0 else pp[u-1];phone.append(p);left.append(l);parent.append(nodes[tuple(path[:-1])]);depthd.append(u+1);terminal.append([])
   nodes[tuple(path[:-1])] if False else None
  terminal[nodes[tuple(pp)]].append(wi_by[w])
 # acoustic states for each nonroot node: first/last observed phase of L|left|phone,
 # with fully marginalized phone backoff when that class is absent
 cls=[];typ=[];node=[];phase=[];pred=[];startflag=[];termwid=[];termstate=[];nodestates=[None]
 for nid in range(1,len(nodes)):
  p=phone[nid];l=left[nid];basek=f'L|{l}|{p}';nn2=nph.get(basek,0);states=[]
  qs=sorted(set(int(round(x)) for x in np.linspace(0,nn2-1,min(per,nn2)))) if nn2 else []
  keys=[basek+'#p'+str(q) for q in qs]
  use=[]
  # Continuous-speech control: L|<w>|phone encodes an utterance/pause edge and is
  # systematically wrong at word onsets inside running speech. TRIEINIT=backoff
  # replaces it with the context-marginalized phone as a controlled ablation.
  force_init_backoff=os.environ.get('TRIEINIT','pause')=='backoff' and depthd[nid]==1
  if keys and all(k in ni for k in keys) and not force_init_backoff:use=[(ni[k],0) for k in keys]
  else:
   pkeys=sorted([k for k in pnames if k.startswith(p+'#p')],key=lambda x:int(x.rsplit('#p',1)[1]))
   qs2=sorted(set(int(round(x)) for x in np.linspace(0,len(pkeys)-1,min(per,len(pkeys))))) if pkeys else []
   use=[(pni[pkeys[q]],1) for q in qs2]
  if not use:
   nodestates.append(None);continue
  # first state externally starts at depth1, otherwise follows parent final state;
  # later phases follow the preceding phase.
  loc=[]
  for q,(cc,tt) in enumerate(use):
   s=len(cls);loc.append(s);cls.append(cc);typ.append(tt);node.append(nid);phase.append(q)
   if q==0:
    pred.append(-2 if depthd[nid]==1 else -1)  # parent final patched below
    startflag.append(1 if depthd[nid]==1 else 0)
   else:
    pred.append(s-1);startflag.append(0)
  nodestates.append(tuple(loc))
 # patch parent-final predecessor references
 for nid in range(1,len(nodes)):
  st=nodestates[nid]
  if not st:continue
  if depthd[nid]>1:
   ps=nodestates[parent[nid]]
   if ps:pred[st[0]]=ps[-1]
 # terminal entries point at final acoustic state of their node
 for nid,ws in enumerate(terminal):
  st=nodestates[nid] if nid<len(nodestates) else None
  if st:
   for wid in ws:termwid.append(wid);termstate.append(st[-1])
 arr=lambda x,d=np.int32:np.array(x,dtype=d)
 return {'cls':arr(cls),'typ':arr(typ),'node':arr(node),'phase':arr(phase),'pred':arr(pred),'startflag':arr(startflag),'termwid':arr(termwid),'termstate':arr(termstate),'depth':arr([depthd[n] for n in node]),'nstates':len(cls),'nnodes':len(nodes),'entries':len(vocab)}


def build_trie_context_lexicon(vocab,entries,model,pmf,per=2):
 # Context-variant pronunciation trie. Unlike the first prototype, a node is copied
 # for each possible right context of its center phone. This is the standard explicit
 # finite-state way to use context-dependent units in a shared-prefix lexicon:
 # continuation hypotheses carry separate acoustic copies, and only copies compatible
 # with the actually taken child can advance. No future audio is consumed.
 ni={k:i for i,k in enumerate(model['names'])};nph=model['nphases'];pnames=pmf['names'];pni={k:i for i,k in enumerate(pnames)}
 nodes={():0};phone=[''];left=[''];parent=[-1];depthd=[0];terminal=[[]];children=[[]];wi_by={w:i for i,w in enumerate(vocab)}
 for w in vocab:
  if w not in entries or w.startswith('<ph_'):continue
  pp=[str(p).casefold() for p in entries[w]]
  if not pp:continue
  path=[]
  for u,p in enumerate(pp):
   path.append(p);tup=tuple(path)
   if tup not in nodes:
    nodes[tup]=len(nodes);l='<w>' if u==0 else pp[u-1];phone.append(p);left.append(l);parent.append(nodes[tuple(path[:-1])]);depthd.append(u+1);terminal.append([]);children.append([])
    if path[:-1]:children[nodes[tuple(path[:-1])]].append(nodes[tup])
  terminal[nodes[tuple(pp)]].append(wi_by[w])
 def class_keys(basek):
  nn=nph.get(basek,0)
  if nn<=0:return []
  qs=sorted(set(int(round(x)) for x in np.linspace(0,nn-1,min(per,nn))))
  ks=[basek+'#p'+str(q) for q in qs]
  return ks if all(k in ni for k in ks) else []
 def phone_backoff(p):
  pkeys=sorted([k for k in pnames if k.startswith(p+'#p')],key=lambda x:int(x.rsplit('#p',1)[1]))
  if not pkeys:return []
  qs=sorted(set(int(round(x)) for x in np.linspace(0,len(pkeys)-1,min(per,len(pkeys)))))
  return [(pni[pkeys[q]],1) for q in qs]
 def unit_use(p,l,r,dep):
  # Boundary-backoff mirrors the validated scan representation: initial phones use
  # known right context rather than pause-edge <w>; final phones use known left
  # context because the following cross-word context is unknown in continuous speech.
  if dep==1 and r=='</w>':
   return phone_backoff(p)
  cand=[]
  if dep==1:cand=[f'R|{p}|{r}']
  elif r=='</w>':cand=[f'L|{l}|{p}']
  else:cand=[f'{l}|{p}|{r}',f'R|{p}|{r}',f'L|{l}|{p}']
  for bk in cand:
   ks=class_keys(bk)
   if ks:return [(ni[k],0) for k in ks]
  return phone_backoff(p)
 cls=[];typ=[];node=[];phase=[];pred=[];startflag=[];termwid=[];termstate=[];varkey=[]
 nodevars={}
 for nid in range(1,len(nodes)):
  p=phone[nid];l=left[nid];dep=depthd[nid]
  rs=[phone[c] for c in children[nid]]
  if terminal[nid]:rs=rs+['</w>']
  seen=[]
  for r in rs:
   if r in seen:continue
   seen.append(r)
   use=unit_use(p,l,r,dep)
   if not use:continue
   loc=[]
   for q,(cc,tt) in enumerate(use):
    st=len(cls);loc.append(st);cls.append(cc);typ.append(tt);node.append(nid);phase.append(q);varkey.append((nid,r))
    if q==0:
     pred.append(-2 if dep==1 else -1);startflag.append(1 if dep==1 else 0)
    else:
     pred.append(st-1);startflag.append(0)
   nodevars[(nid,r)]=tuple(loc)
 # Patch internal predecessor references: parent variant keyed by this node's phone.
 for nid in range(1,len(nodes)):
  if depthd[nid]<=1:continue
  pv=nodevars.get((parent[nid],phone[nid]))
  if not pv:continue
  for r in [phone[c] for c in children[nid]]+(['</w>'] if terminal[nid] else []):
   st=nodevars.get((nid,r))
   if st:pred[st[0]]=pv[-1]
 # terminal output only from terminal variants whose right context is word end
 for nid,ws in enumerate(terminal):
  st=nodevars.get((nid,'</w>'))
  if st:
   for wid in ws:termwid.append(wid);termstate.append(st[-1])
 arr=lambda x,d=np.int32:np.array(x,dtype=d)
 return {'cls':arr(cls),'typ':arr(typ),'node':arr(node),'phase':arr(phase),'pred':arr(pred),'startflag':arr(startflag),'termwid':arr(termwid),'termstate':arr(termstate),'depth':arr([depthd[n] for n in node]),'nstates':len(cls),'nnodes':len(nodes),'entries':len(vocab),'variants':len(nodevars),'varkey':varkey}

@njit(cache=True)
def trie_beam(emi,fcost,lexcls,pred,startflag,termstate,termwid,inrowptr,inprev,incost,lmrowconst,up,alpha,unigram,wiparr,fp,enter,exitp,lmscale,emap,use_emap,advpen,occpen,durmean,durstd,durpen,durmin,durmax):
 # Repaired research version: word insertion is charged once at terminal output,
 # and best backoff predecessor rows are cached once per frame rather than scanning
 # the whole vocabulary for every active terminal.
 # startsrow/endsrow are incoming sparse-LM edge CSR arrays keyed by next word.
 S=len(lexcls);T=len(fcost);V=len(unigram);INF=1e30
 prevp=np.full(S,INF,dtype=np.float32);curstart=np.full(S,-1,dtype=np.int16)
 curbase=np.full(S,INF,dtype=np.float32);curpred=np.full(S,-3,dtype=np.int16)
 endnow=np.full((T,V),INF,dtype=np.float32)
 localnow=np.full((T,V),INF,dtype=np.float32)
 startnow=np.full((T,V),-1,dtype=np.int16)
 minend=np.full(T,INF,dtype=np.float32);basebest=np.full(T,INF,dtype=np.float32);minendwid=np.full(T,-1,dtype=np.int16)
 bp=np.zeros((T,S),dtype=np.uint8);fwill=np.zeros(T,dtype=np.uint8);startsrc=np.zeros(T,dtype=np.uint8)
 wordstate=np.full(V,-1,dtype=np.int64)
 for q in range(len(termwid)):wordstate[termwid[q]]=termstate[q]
 fprev=0.0;fhist=np.full(T,INF,dtype=np.float32);la=np.log(alpha);fillpred=np.int16(-2)
 for t in range(T):
  newp=np.empty(S,dtype=np.float32);newstart=np.empty(S,dtype=np.int16);newbase=np.empty(S,dtype=np.float32);newpred=np.empty(S,dtype=np.int16)
  # filler history before lexical start
  ge=INF
  if t>0:ge=minend[t-1]
  base_start=fprev+exitp;ssrc=0
  if ge<base_start:base_start=ge;ssrc=1
  startsrc[t]=ssrc
  # acoustic self loops
  for s in range(S):
   ei=emap[s] if use_emap else s;ec=emi[ei,t]
   newp[s]=prevp[s]+ec+occpen;newstart[s]=curstart[s];newbase[s]=curbase[s];newpred[s]=curpred[s]
  # deterministic trie/prefix advancement
  for s in range(S):
   pi=pred[s]
   if pi>=0:
    ei=emap[s] if use_emap else s;val=prevp[pi]+emi[ei,t]+advpen+occpen
    if val<newp[s]:newp[s]=val;newstart[s]=curstart[pi];newbase[s]=curbase[pi];newpred[s]=curpred[pi];bp[t,s]=1
  # external word starts into depth-1 first states; acoustic path cost comes from
  # filler/predecessor exactly once, while only the incremental LM cost is deferred.
  startpredid=np.int16(fillpred if ssrc==0 else minendwid[t-1] if t>0 else -2)
  for s in range(S):
   if startflag[s]:
    ei=emap[s] if use_emap else s;val=base_start+emi[ei,t]+occpen
    if val<newp[s]:newp[s]=val;newstart[s]=t;newbase[s]=base_start;newpred[s]=startpredid;bp[t,s]=2
  # filler advance after lexical ends
  fold=fprev;fc=fcost[t]+fp
  if ge+enter<fold:
   fnew=ge+enter+fc;fwill[t]=1
   if t>0:fillpred=minendwid[t-1]
  else:fnew=fold+fc;fwill[t]=0
  fprev=fnew;fhist[t]=fprev
  # terminal outputs. For each terminal word reconstruct transition cost at the
  # acoustic word-start frame using previous ended words/filler and sparse bigrams.
  for q in range(len(termwid)):
   stt=termstate[q];w=termwid[q];raw=newp[stt];st=newstart[stt]
   if raw>=INF/2 or st<0:continue
   # Word-start paths already carry the predecessor/filler cumulative cost through
   # base_start. Adding endnow again at terminal double-counts the whole history and
   # causes exponential numerical blowup. At lmscale=0 there is therefore no extra
   # transition term at all; LM-aware transition deltas must be stored separately at
   # word start before they can be reintroduced safely.
   tr=0.0
   if lmscale!=0.0:
    pw=newpred[stt]
    if pw==-2:
     tr=lmscale*unigram[w]
    elif pw>=0:
     best=lmscale*(lmrowconst[pw]-la-np.log(up[w]))
     for z in range(inrowptr[w],inrowptr[w+1]):
      if inprev[z]==pw and lmscale*incost[z]<best:best=lmscale*incost[z]
     tr=best
   dpen=0.0;ln=float(t-st+1)
   if durpen!=0.0:
    z=(ln-durmean[w])/max(durstd[w],1.0);dpen=durpen*z*z
   if ln>=durmin[w] and ln<=durmax[w]:
    endnow[t,w]=raw+tr+wiparr[w]+dpen
    localnow[t,w]=raw-newbase[stt]
    startnow[t,w]=st
  me=INF;bb=INF;mw=-1
  for v in range(V):
   if endnow[t,v]<me:me=endnow[t,v];mw=v
   pc=endnow[t,v]+lmscale*lmrowconst[v]
   if pc<bb:bb=pc
  minend[t]=me;basebest[t]=bb;minendwid[t]=mw
  prevp=newp;curstart=newstart;curbase=newbase;curpred=newpred
 # Backtrace the best final filler-or-word path. LM scale zero is the controlled
 # configuration here, so the best predecessor at a word boundary is simply the
 # minimum terminal row; explicit LM predecessor identity is not yet stored.
 final=fhist[T-1];fs=1;fw=-1;fv=INF
 for v in range(V):
  if endnow[T-1,v]<fv:fv=endnow[T-1,v];fw=v
 if fv<final:final=fv;fs=0
 events=[];t=T-1;infiller=(fs==1);w=fw;steps=0
 while t>=0 and steps<T+V:
  steps+=1
  if infiller:
   if fwill[t]==0:
    t-=1;continue
   # filler entered after the best word ending at t-1
   t-=1
   if t<0:break
   bw=-1;bv=INF
   for v in range(V):
    if endnow[t,v]<bv:bv=endnow[t,v];bw=v
   if bw<0:break
   w=bw;infiller=False;continue
  if w<0:break
  state=wordstate[w]
  if state<0:break
  endt=t;startt=t;bad=False
  while t>=0:
   b=bp[t,state]
   if b==0:
    t-=1;continue
   if b==1:
    state=pred[state];t-=1
    if state<0:bad=True;break
    continue
   startt=t;break
  if bad:break
  events.append((w,startt,endt))
  t=startt-1
  if t<0:break
  if startsrc[startt]==0:infiller=True
  else:
   bw=-1;bv=INF
   for v in range(V):
    if endnow[t,v]<bv:bv=endnow[t,v];bw=v
   if bw<0:break
   w=bw
 events.reverse()
 return fhist,endnow,localnow,startnow,bp,fwill,startsrc,events,final

@njit(cache=True)
def trie_beam_phoneocc(emi,fcost,lexcls,pred,startflag,termstate,termwid,inrowptr,inprev,incost,lmrowconst,up,alpha,unigram,wiparr,fp,enter,exitp,lmscale,emap,use_emap,advpen,occpen,durmean,durstd,durpen,durmin,durmax,depth,phcost,pdurscale,statecap):
 # Repaired research version: word insertion is charged once at terminal output,
 # and best backoff predecessor rows are cached once per frame rather than scanning
 # the whole vocabulary for every active terminal.
 # startsrow/endsrow are incoming sparse-LM edge CSR arrays keyed by next word.
 S=len(lexcls);T=len(fcost);V=len(unigram);INF=1e30
 prevp=np.full(S,INF,dtype=np.float32);curstart=np.full(S,-1,dtype=np.int16)
 curbase=np.full(S,INF,dtype=np.float32);curpred=np.full(S,-3,dtype=np.int16);curpend=np.full(S,-1,dtype=np.int16);curocc=np.zeros(S,dtype=np.int16)
 endnow=np.full((T,V),INF,dtype=np.float32)
 localnow=np.full((T,V),INF,dtype=np.float32)
 startnow=np.full((T,V),-1,dtype=np.int16)
 predwidnow=np.full((T,V),-2,dtype=np.int16);predendnow=np.full((T,V),-1,dtype=np.int16);endstartnow=np.full((T,V),-1,dtype=np.int16)
 minend=np.full(T,INF,dtype=np.float32);basebest=np.full(T,INF,dtype=np.float32);minendwid=np.full(T,-1,dtype=np.int16)
 bp=np.zeros((T,S),dtype=np.uint8);fwill=np.zeros(T,dtype=np.uint8);startsrc=np.zeros(T,dtype=np.uint8)
 wordstate=np.full(V,-1,dtype=np.int64)
 for q in range(len(termwid)):wordstate[termwid[q]]=termstate[q]
 fprev=0.0;fhist=np.full(T,INF,dtype=np.float32);la=np.log(alpha);fillpred=np.int16(-2);fillpend=np.int16(-1)
 for t in range(T):
  newp=np.empty(S,dtype=np.float32);newstart=np.empty(S,dtype=np.int16);newbase=np.empty(S,dtype=np.float32);newpred=np.empty(S,dtype=np.int16);newpend=np.empty(S,dtype=np.int16);newocc=np.zeros(S,dtype=np.int16)
  # filler history before lexical start
  ge=INF
  if t>0:ge=minend[t-1]
  base_start=fprev+exitp;ssrc=0
  if ge<base_start:base_start=ge;ssrc=1
  startsrc[t]=ssrc
  # acoustic self loops
  for s in range(S):
   ei=emap[s] if use_emap else s;ec=emi[ei,t]
   if curocc[s]<statecap:
    newp[s]=prevp[s]+ec+occpen;newstart[s]=curstart[s];newbase[s]=curbase[s];newpred[s]=curpred[s];newpend[s]=curpend[s];newocc[s]=curocc[s]+1
   else:newp[s]=INF;newstart[s]=curstart[s];newbase[s]=curbase[s];newpred[s]=curpred[s];newpend[s]=curpend[s]
  # deterministic trie/prefix advancement
  for s in range(S):
   pi=pred[s]
   if pi>=0:
    ei=emap[s] if use_emap else s;val=prevp[pi]+emi[ei,t]+advpen+occpen
    if depth[s]==depth[pi]:occt=curocc[pi]+1
    else:
     rr=curocc[pi]
     if rr>phcost.shape[1]-1:rr=phcost.shape[1]-1
     val+=phcost[pi,rr]*pdurscale;occt=1
    if val<newp[s]:newp[s]=val;newstart[s]=curstart[pi];newbase[s]=curbase[pi];newpred[s]=curpred[pi];newpend[s]=curpend[pi];newocc[s]=occt;bp[t,s]=1
  # external word starts into depth-1 first states; acoustic path cost comes from
  # filler/predecessor exactly once, while only the incremental LM cost is deferred.
  startpredid=np.int16(fillpred if ssrc==0 else minendwid[t-1] if t>0 else -2);startpend=np.int16(fillpend if ssrc==0 else t-1 if t>0 else -1)
  for s in range(S):
   if startflag[s]:
    ei=emap[s] if use_emap else s;val=base_start+emi[ei,t]+occpen
    if val<newp[s]:newp[s]=val;newstart[s]=t;newbase[s]=base_start;newpred[s]=startpredid;newpend[s]=startpend;newocc[s]=1;bp[t,s]=2
  # filler advance after lexical ends
  fold=fprev;fc=fcost[t]+fp
  if ge+enter<fold:
   fnew=ge+enter+fc;fwill[t]=1
   if t>0:fillpred=minendwid[t-1];fillpend=np.int16(t-1)
  else:fnew=fold+fc;fwill[t]=0
  fprev=fnew;fhist[t]=fprev
  # terminal outputs. For each terminal word reconstruct transition cost at the
  # acoustic word-start frame using previous ended words/filler and sparse bigrams.
  for q in range(len(termwid)):
   stt=termstate[q];w=termwid[q];st=newstart[stt]
   if st<0 or newp[stt]>=INF/2:continue
   rr=newocc[stt]
   if rr>phcost.shape[1]-1:rr=phcost.shape[1]-1
   raw=newp[stt]+phcost[stt,rr]*pdurscale
   # Word-start paths already carry the predecessor/filler cumulative cost through
   # base_start. Adding endnow again at terminal double-counts the whole history and
   # causes exponential numerical blowup. At lmscale=0 there is therefore no extra
   # transition term at all; LM-aware transition deltas must be stored separately at
   # word start before they can be reintroduced safely.
   tr=0.0
   if lmscale!=0.0:
    pw=newpred[stt]
    if pw==-2:
     tr=lmscale*unigram[w]
    elif pw>=0:
     best=lmscale*(lmrowconst[pw]-la-np.log(up[w]))
     for z in range(inrowptr[w],inrowptr[w+1]):
      if inprev[z]==pw and lmscale*incost[z]<best:best=lmscale*incost[z]
     tr=best
   dpen=0.0;ln=float(t-st+1)
   if durpen!=0.0:
    z=(ln-durmean[w])/max(durstd[w],1.0);dpen=durpen*z*z
   if ln>=durmin[w] and ln<=durmax[w]:
    endnow[t,w]=raw+tr+wiparr[w]+dpen
    localnow[t,w]=raw-newbase[stt]
    startnow[t,w]=st;predwidnow[t,w]=newpred[stt];predendnow[t,w]=newpend[stt]
  me=INF;bb=INF;mw=-1
  for v in range(V):
   if endnow[t,v]<me:me=endnow[t,v];mw=v
   pc=endnow[t,v]+lmscale*lmrowconst[v]
   if pc<bb:bb=pc
  minend[t]=me;basebest[t]=bb;minendwid[t]=mw
  prevp=newp;curstart=newstart;curbase=newbase;curpred=newpred;curpend=newpend;curocc=newocc
 # Exact boundary backtrace. Terminal rows store the predecessor identity/end
 # captured when the word-start hypothesis was created, so reconstructing the
 # chain does not greedily substitute an independently best word at each boundary.
 final=fhist[T-1];fs=1;fw=-1;fv=INF
 for v in range(V):
  if endnow[T-1,v]<fv:fv=endnow[T-1,v];fw=v
 if fv<final:final=fv;fs=0
 events=[]
 if fs==1:
  w=fillpred;t=int(fillpend)
 else:
  w=fw;t=T-1
 steps=0
 while t>=0 and w>=0 and steps<V:
  steps+=1
  st=int(endstartnow[t,w])
  if st<0:break
  events.append((w,st,t))
  pw=int(predwidnow[t,w]);pe=int(predendnow[t,w])
  if pw<0 or pe<0:break
  w=pw;t=pe
 events.reverse()
 return fhist,endnow,localnow,startnow,bp,fwill,startsrc,events,final


def incoming_csr(lm,V):
 order=np.argsort(lm['edge_next'],kind='stable');nxt=lm['edge_next'][order].astype(np.int64);prev=lm['edge_prev'][order].astype(np.int32);cost=lm['edge_cost'][order].astype(np.float32)
 row=np.zeros(V+1,dtype=np.int64)
 for x in nxt:row[int(x)+1]+=1
 for i in range(V):row[i+1]+=row[i]
 return row,prev,cost

def decode_trie(Z,lex,lm,emi_args,wip=20.0,fp=0.0,enter=0.0,exitp=0.0,lmscale=1.0,advpen=0.0,ascale=1.0):
 import sys
 sys.path.insert(0,'/tmp')
 from test_continuous_unigram_beam import emissions_lexicon
 emi,emap=emissions_lexicon(Z,lex,*emi_args);emi=emi*ascale
 # filler is supplied by caller in frame loop normally; this helper expects exact fc
 raise RuntimeError('use decode_trie_fc; filler is explicit')
 
def decode_trie_fc(emi,fc,lex,lm,wip=20.0,fp=0.0,enter=0.0,exitp=0.0,lmscale=1.0,advpen=0.0,emap=None,occpen=0.0,durmean=None,durstd=None,durpen=0.0,durmin=None,durmax=None):
 V=len(lm['unigram']);row,prev,cost=incoming_csr(lm,V)
 if emap is None:em=np.arange(lex['nstates'],dtype=np.int64);use=False
 else:em=emap.astype(np.int64);use=True
 wiparr=np.full(V,float(wip),dtype=np.float32) if np.ndim(wip)==0 else np.asarray(wip,dtype=np.float32)
 if durmean is None:durmean=np.zeros(V,dtype=np.float32)
 if durstd is None:durstd=np.ones(V,dtype=np.float32)
 if durmin is None:durmin=np.zeros(V,dtype=np.float32)
 if durmax is None:durmax=np.full(V,10000.0,dtype=np.float32)
 return trie_beam(emi.astype(np.float32),fc.astype(np.float32),lex['cls'].astype(np.int64),lex['pred'].astype(np.int64),lex['startflag'].astype(np.int64),lex['termstate'].astype(np.int64),lex['termwid'].astype(np.int64),row,prev,cost,lm['rowconst'].astype(np.float32),lm['up'].astype(np.float32),float(lm['alpha']),lm['unigram'].astype(np.float32),wiparr,float(fp),float(enter),float(exitp),float(lmscale),em.astype(np.int64),use,float(advpen),float(occpen),np.asarray(durmean,dtype=np.float32),np.asarray(durstd,dtype=np.float32),float(durpen),np.asarray(durmin,dtype=np.float32),np.asarray(durmax,dtype=np.float32))


def decode_trie_phoneocc_fc(emi,fc,lex,lm,wip=20.0,fp=0.0,enter=0.0,exitp=0.0,lmscale=1.0,advpen=0.0,emap=None,occpen=0.0,durmean=None,durstd=None,durpen=0.0,durmin=None,durmax=None,phcost=None,pdurscale=0.5,statecap=48):
 V=len(lm['unigram']);row,prev,cost=incoming_csr(lm,V)
 if emap is None:em=np.arange(lex['nstates'],dtype=np.int64);use=False
 else:em=emap.astype(np.int64);use=True
 wiparr=np.full(V,float(wip),dtype=np.float32) if np.ndim(wip)==0 else np.asarray(wip,dtype=np.float32)
 if durmean is None:durmean=np.zeros(V,dtype=np.float32)
 if durstd is None:durstd=np.ones(V,dtype=np.float32)
 if durmin is None:durmin=np.zeros(V,dtype=np.float32)
 if durmax is None:durmax=np.full(V,10000.0,dtype=np.float32)
 if phcost is None:phcost=np.zeros((lex['nstates'],49),dtype=np.float32)
 return trie_beam_phoneocc(emi.astype(np.float32),fc.astype(np.float32),lex['cls'].astype(np.int64),lex['pred'].astype(np.int64),lex['startflag'].astype(np.int64),lex['termstate'].astype(np.int64),lex['termwid'].astype(np.int64),row,prev,cost,lm['rowconst'].astype(np.float32),lm['up'].astype(np.float32),float(lm['alpha']),lm['unigram'].astype(np.float32),wiparr,float(fp),float(enter),float(exitp),float(lmscale),em.astype(np.int64),use,float(advpen),float(occpen),np.asarray(durmean,dtype=np.float32),np.asarray(durstd,dtype=np.float32),float(durpen),np.asarray(durmin,dtype=np.float32),np.asarray(durmax,dtype=np.float32),lex['depth'].astype(np.int64),np.asarray(phcost,dtype=np.float32),float(pdurscale),int(statecap))

@njit(cache=True)
def insert_hyp(costs,starts,bases,preds,cost,start,base,pred,K):
 # Keep the best cost for each distinct start frame, then the best K distinct
 # starts. This is deliberately not plain Viterbi: terminal duration evidence must
 # be able to choose a later start even when negative-density acoustics made an
 # earlier start cheaper before the word end.
 for q in range(K):
  if starts[q]==start:
   if cost<costs[q]:costs[q]=cost;bases[q]=base;preds[q]=pred
   return
 pos=-1
 for q in range(K):
  if starts[q]<0 or cost<costs[q]:pos=q;break
 if pos<0:return
 for q in range(K-1,pos,-1):
  costs[q]=costs[q-1];starts[q]=starts[q-1];bases[q]=bases[q-1];preds[q]=preds[q-1]
 costs[pos]=cost;starts[pos]=start;bases[pos]=base;preds[pos]=pred

@njit(cache=True)
def trie_beam_multistart(emi,fcost,lexcls,pred,startflag,termstate,termwid,wiparr,fp,enter,exitp,lmscale,emap,use_emap,advpen,occpen,durmean,durstd,durpen,durmin,durmax,K):
 # Forward-only multi-start diagnostic beam. It trades exact backtrace for the
 # key controlled variable missing in the previous decoder: several distinct word
 # start times per acoustic state. Terminal outputs are scored both cumulatively
 # and as filler-normalized local margins.
 S=len(lexcls);T=len(fcost);V=len(wiparr);INF=1e30
 pcost=np.full((S,K),INF,dtype=np.float32);pstart=np.full((S,K),-1,dtype=np.int16)
 pactive=np.empty(S,dtype=np.int32);pnact=0
 pbase=np.full((S,K),INF,dtype=np.float32);ppred=np.full((S,K),-3,dtype=np.int16)
 endnow=np.full((T,V),INF,dtype=np.float32)
 marginnow=np.full((T,V),-INF,dtype=np.float32)
 startnow=np.full((T,V),-1,dtype=np.int16)
 margin2now=np.full((T,V),-INF,dtype=np.float32)
 start2now=np.full((T,V),-1,dtype=np.int16)
 pref=np.empty(T+1,dtype=np.float32);acc=0.0;pref[0]=0.0
 for t in range(T):acc+=fcost[t];pref[t+1]=acc
 minend=np.full(T,INF,dtype=np.float32);minendwid=np.full(T,-1,dtype=np.int16)
 fprev=0.0;fhist=np.full(T,INF,dtype=np.float32)
 for t in range(T):
  ncost=np.full((S,K),INF,dtype=np.float32);nstart=np.full((S,K),-1,dtype=np.int16)
  nbase=np.full((S,K),INF,dtype=np.float32);npred=np.full((S,K),-3,dtype=np.int16)
  ge=INF
  if t>0:ge=minend[t-1]
  base_start=fprev+exitp;ssrc=0
  if ge<base_start:base_start=ge;ssrc=1
  # self loops
  for s in range(S):
   ei=emap[s] if use_emap else s;ec=emi[ei,t]+occpen
   for q in range(K):
    if pstart[s,q]>=0:
     insert_hyp(ncost[s],nstart[s],nbase[s],npred[s],pcost[s,q]+ec,pstart[s,q],pbase[s,q],ppred[s,q],K)
  # deterministic trie advancement
  for s in range(S):
   pi=pred[s]
   if pi>=0:
    ei=emap[s] if use_emap else s;ec=emi[ei,t]+occpen+advpen
    for q in range(K):
     if pstart[pi,q]>=0:
      insert_hyp(ncost[s],nstart[s],nbase[s],npred[s],pcost[pi,q]+ec,pstart[pi,q],pbase[pi,q],ppred[pi,q],K)
  # external starts
  startpredid=np.int16(fillpred if ssrc==0 else minendwid[t-1] if t>0 else -2);startpend=np.int16(fillpend if ssrc==0 else t-1 if t>0 else -1)
  for s in range(S):
   if startflag[s]:
    ei=emap[s] if use_emap else s;ec=emi[ei,t]+occpen
    insert_hyp(ncost[s],nstart[s],nbase[s],npred[s],base_start+ec,t,base_start,startpredid,K)
  # filler advance
  fold=fprev;fc=fcost[t]+fp
  if ge+enter<fold:
   fnew=ge+enter+fc
   if t>0:fillpred=minendwid[t-1];fillpend=np.int16(t-1)
  else:fnew=fold+fc
  fprev=fnew;fhist[t]=fprev
  # terminal outputs: choose max local margin independently of cumulative ordering
  for z in range(len(termwid)):
   stt=termstate[z];w=termwid[z]
   for q in range(K):
    st=nstart[stt,q];raw=ncost[stt,q]
    if st<0 or raw>=INF/2:continue
    ln=float(t-st+1)
    if ln<durmin[w] or ln>durmax[w]:continue
    zsc=(ln-durmean[w])/max(durstd[w],1.0);dpen=durpen*zsc*zsc
    cum=raw+wiparr[w]+dpen
    marg=(pref[t+1]-pref[st])-(raw-nbase[stt,q])-wiparr[w]-dpen
    if cum<endnow[t,w]:endnow[t,w]=cum;predwidnow[t,w]=npred[stt,q];predendnow[t,w]=npend[stt,q];endstartnow[t,w]=st
    if marg>marginnow[t,w]:
     if startnow[t,w]!=st:margin2now[t,w]=marginnow[t,w];start2now[t,w]=startnow[t,w]
     marginnow[t,w]=marg;startnow[t,w]=st
    elif marg>margin2now[t,w] and startnow[t,w]!=st:margin2now[t,w]=marg;start2now[t,w]=st
  me=INF;mw=-1
  for w in range(V):
   if endnow[t,w]<me:me=endnow[t,w];mw=w
  minend[t]=me;minendwid[t]=mw
  pcost=ncost;pstart=nstart;pbase=nbase;ppred=npred
 return fhist,endnow,marginnow,startnow,minend,minendwid

def decode_trie_multistart_fc(emi,fc,lex,lm,wip=20.0,fp=0.0,enter=0.0,exitp=0.0,lmscale=0.0,advpen=0.0,emap=None,occpen=0.0,durmean=None,durstd=None,durpen=0.0,durmin=None,durmax=None,K=2):
 V=len(lm['unigram'])
 if emap is None:em=np.arange(lex['nstates'],dtype=np.int64);use=False
 else:em=emap.astype(np.int64);use=True
 wiparr=np.full(V,float(wip),dtype=np.float32) if np.ndim(wip)==0 else np.asarray(wip,dtype=np.float32)
 if durmean is None:durmean=np.zeros(V,dtype=np.float32)
 if durstd is None:durstd=np.ones(V,dtype=np.float32)
 if durmin is None:durmin=np.zeros(V,dtype=np.float32)
 if durmax is None:durmax=np.full(V,10000.0,dtype=np.float32)
 return trie_beam_multistart(emi.astype(np.float32),fc.astype(np.float32),lex['cls'].astype(np.int64),lex['pred'].astype(np.int64),lex['startflag'].astype(np.int64),lex['termstate'].astype(np.int64),lex['termwid'].astype(np.int64),wiparr,float(fp),float(enter),float(exitp),float(lmscale),em.astype(np.int64),use,float(advpen),float(occpen),np.asarray(durmean,dtype=np.float32),np.asarray(durstd,dtype=np.float32),float(durpen),np.asarray(durmin,dtype=np.float32),np.asarray(durmax,dtype=np.float32),int(K))


@njit(cache=True)
def insert_hyp_occ(costs,starts,bases,preds,occs,cost,start,base,pred,occ,K):
 for q in range(K):
  if starts[q]==start:
   if cost<costs[q]:costs[q]=cost;bases[q]=base;preds[q]=pred;occs[q]=occ
   return
 pos=-1
 for q in range(K):
  if starts[q]<0 or cost<costs[q]:pos=q;break
 if pos<0:return
 for q in range(K-1,pos,-1):
  costs[q]=costs[q-1];starts[q]=starts[q-1];bases[q]=bases[q-1];preds[q]=preds[q-1];occs[q]=occs[q-1]
 costs[pos]=cost;starts[pos]=start;bases[pos]=base;preds[pos]=pred;occs[pos]=occ

@njit(cache=True)
def trie_beam_multistart_occcap(emi,fcost,lexcls,pred,startflag,termstate,termwid,wiparr,fp,enter,exitp,emap,use_emap,advpen,occpen,durmean,durstd,durpen,durmin,durmax,K,statecap,statemin):
 # Multistart beam with a hard occupancy cap per acoustic endpoint state. This is
 # a deliberately simple explicit duration rule: a phase may not consume unlimited
 # trailing silence merely because its continuous density is negative there.
 S=len(lexcls);T=len(fcost);V=len(wiparr);INF=1e30
 pcost=np.full((S,K),INF,dtype=np.float32);pstart=np.full((S,K),-1,dtype=np.int16)
 pactive=np.empty(S,dtype=np.int32);pnact=0
 pbase=np.full((S,K),INF,dtype=np.float32);ppred=np.full((S,K),-3,dtype=np.int16);ppend=np.full((S,K),-1,dtype=np.int16);pocc=np.zeros((S,K),dtype=np.int16)
 endnow=np.full((T,V),INF,dtype=np.float32);marginnow=np.full((T,V),-INF,dtype=np.float32);startnow=np.full((T,V),-1,dtype=np.int16);margin2now=np.full((T,V),-INF,dtype=np.float32);start2now=np.full((T,V),-1,dtype=np.int16);predwidnow=np.full((T,V),-2,dtype=np.int16);predendnow=np.full((T,V),-1,dtype=np.int16);endstartnow=np.full((T,V),-1,dtype=np.int16)
 pref=np.empty(T+1,dtype=np.float32);acc=0.0;pref[0]=0.0
 for t in range(T):acc+=fcost[t];pref[t+1]=acc
 minend=np.full(T,INF,dtype=np.float32);minendwid=np.full(T,-1,dtype=np.int16);fprev=0.0;fhist=np.full(T,INF,dtype=np.float32);fillpred=np.int16(-2);fillpend=np.int16(-1)
 for t in range(T):
  ncost=np.full((S,K),INF,dtype=np.float32);nstart=np.full((S,K),-1,dtype=np.int16)
  nbase=np.full((S,K),INF,dtype=np.float32);npred=np.full((S,K),-3,dtype=np.int16);npend=np.full((S,K),-1,dtype=np.int16);nocc=np.zeros((S,K),dtype=np.int16)
  ge=INF
  if t>0:ge=minend[t-1]
  base_start=fprev+exitp;ssrc=0
  if ge<base_start:base_start=ge;ssrc=1
  for s in range(S):
   ei=emap[s] if use_emap else s;ec=emi[ei,t]+occpen
   for q in range(K):
    if pstart[s,q]>=0 and pocc[s,q]<statecap:
     insert_hyp_occ(ncost[s],nstart[s],nbase[s],npred[s],nocc[s],pcost[s,q]+ec,pstart[s,q],pbase[s,q],ppred[s,q],pocc[s,q]+1,K)
  for s in range(S):
   pi=pred[s]
   if pi>=0:
    ei=emap[s] if use_emap else s;ec=emi[ei,t]+occpen+advpen
    for q in range(K):
     if pstart[pi,q]>=0 and pocc[pi,q]>=statemin:
      insert_hyp_occ(ncost[s],nstart[s],nbase[s],npred[s],nocc[s],pcost[pi,q]+ec,pstart[pi,q],pbase[pi,q],ppred[pi,q],1,K)
  startpredid=np.int16(fillpred if ssrc==0 else minendwid[t-1] if t>0 else -2);startpend=np.int16(fillpend if ssrc==0 else t-1 if t>0 else -1)
  for s in range(S):
   if startflag[s]:
    ei=emap[s] if use_emap else s;ec=emi[ei,t]+occpen
    insert_hyp_occ(ncost[s],nstart[s],nbase[s],npred[s],nocc[s],base_start+ec,t,base_start,startpredid,1,K)
  fold=fprev;fc=fcost[t]+fp
  if ge+enter<fold:
   fnew=ge+enter+fc
   if t>0:fillpred=minendwid[t-1];fillpend=np.int16(t-1)
  else:fnew=fold+fc
  fprev=fnew;fhist[t]=fprev
  for z in range(len(termwid)):
   stt=termstate[z];w=termwid[z]
   for q in range(K):
    st=nstart[stt,q];raw=ncost[stt,q]
    if st<0 or raw>=INF/2 or nocc[stt,q]<statemin:continue
    ln=float(t-st+1)
    if ln<durmin[w] or ln>durmax[w]:continue
    zz=(ln-durmean[w])/max(durstd[w],1.0);dpen=durpen*zz*zz
    cum=raw+wiparr[w]+dpen
    marg=(pref[t+1]-pref[st])-(raw-nbase[stt,q])-wiparr[w]-dpen
    if cum<endnow[t,w]:endnow[t,w]=cum;predwidnow[t,w]=npred[stt,q];predendnow[t,w]=npend[stt,q];endstartnow[t,w]=st
    if marg>marginnow[t,w]:
     if startnow[t,w]!=st:margin2now[t,w]=marginnow[t,w];start2now[t,w]=startnow[t,w]
     marginnow[t,w]=marg;startnow[t,w]=st
    elif marg>margin2now[t,w] and startnow[t,w]!=st:margin2now[t,w]=marg;start2now[t,w]=st
  me=INF;mw=-1
  for w in range(V):
   if endnow[t,w]<me:me=endnow[t,w];mw=w
  minend[t]=me;minendwid[t]=mw
  pcost=ncost;pstart=nstart;pbase=nbase;ppred=npred;pocc=nocc
 return fhist,endnow,marginnow,startnow,minend,minendwid

def decode_trie_multistart_occcap_fc(emi,fc,lex,lm,wip=20.0,fp=0.0,enter=0.0,exitp=0.0,emap=None,advpen=0.0,occpen=0.0,durmean=None,durstd=None,durpen=0.0,durmin=None,durmax=None,K=2,statecap=24,statemin=1):
 V=len(lm['unigram'])
 if emap is None:em=np.arange(lex['nstates'],dtype=np.int64);use=False
 else:em=emap.astype(np.int64);use=True
 wiparr=np.full(V,float(wip),dtype=np.float32) if np.ndim(wip)==0 else np.asarray(wip,dtype=np.float32)
 if durmean is None:durmean=np.zeros(V,dtype=np.float32)
 if durstd is None:durstd=np.ones(V,dtype=np.float32)
 if durmin is None:durmin=np.zeros(V,dtype=np.float32)
 if durmax is None:durmax=np.full(V,10000.0,dtype=np.float32)
 return trie_beam_multistart_occcap(emi.astype(np.float32),fc.astype(np.float32),lex['cls'].astype(np.int64),lex['pred'].astype(np.int64),lex['startflag'].astype(np.int64),lex['termstate'].astype(np.int64),lex['termwid'].astype(np.int64),wiparr,float(fp),float(enter),float(exitp),em.astype(np.int64),use,float(advpen),float(occpen),np.asarray(durmean,dtype=np.float32),np.asarray(durstd,dtype=np.float32),float(durpen),np.asarray(durmin,dtype=np.float32),np.asarray(durmax,dtype=np.float32),int(K),int(statecap),int(statemin))

@njit(cache=True)
def insert_hyp_contrast(costs,starts,bases,preds,pends,occs,ranks,cost,start,base,pred,pend,occ,K,fpref,t,rankmode):
 # Rank alternative starts by filler-contrastive local cost rather than raw
 # cumulative cost. Raw cumulative cost is systematically biased toward late
 # starts; the contrastive cost is the quantity that determines arc margin.
 if rankmode==1:rank=(cost-base)/max(1.0,float(t-start+1))
 else:rank=(cost-base)-(fpref[t+1]-fpref[start])
 for q in range(K):
  if starts[q]>=0 and abs(int(starts[q])-int(start))<=3:
   if rank<ranks[q]:
    costs[q]=cost;bases[q]=base;preds[q]=pred;pends[q]=pend;occs[q]=occ;ranks[q]=rank
   return
 pos=-1
 for q in range(K):
  if starts[q]<0 or rank<ranks[q]:pos=q;break
 if pos<0:return
 for q in range(K-1,pos,-1):
  costs[q]=costs[q-1];starts[q]=starts[q-1];bases[q]=bases[q-1];preds[q]=preds[q-1];pends[q]=pends[q-1];occs[q]=occs[q-1];ranks[q]=ranks[q-1]
 costs[pos]=cost;starts[pos]=start;bases[pos]=base;preds[pos]=pred;pends[pos]=pend;occs[pos]=occ;ranks[pos]=rank

@njit(cache=True)
def trie_beam_multistart_phoneocc_contrast(emi,fcost,lexcls,pred,startflag,termstate,termwid,inrowptr,inprev,incost,lmrowconst,up,alpha,unigram,lmscale,wiparr,fp,enter,exitp,emap,use_emap,advpen,occpen,durmean,durstd,durpen,durmin,durmax,K,statecap,depth,phcost,pdurscale,beamwidth,childptr,childflat,startlist,depthbeam,rankmode):
 # Multistart beam with explicit canonical-phone occupancy. Unlike the endpoint
 # state cap prototype, occupancy survives the two endpoint phases of one phone and
 # is closed with an empirical duration cost when the next phone starts (and at
 # terminal output). This is the same segmental constraint as the controlled scan,
 # but inside the shared-prefix finite-state search.
 S=len(lexcls);T=len(fcost);V=len(wiparr);INF=1e30;maxr=phcost.shape[1]-1;la=np.log(alpha)
 pcost=np.full((S,K),INF,dtype=np.float32);pstart=np.full((S,K),-1,dtype=np.int16)
 pactive=np.empty(S,dtype=np.int32);pnact=0
 pbase=np.full((S,K),INF,dtype=np.float32);ppred=np.full((S,K),-3,dtype=np.int16);ppend=np.full((S,K),-1,dtype=np.int16);pocc=np.zeros((S,K),dtype=np.int16);prank=np.full((S,K),INF,dtype=np.float32)
 endnow=np.full((T,V),INF,dtype=np.float32);marginnow=np.full((T,V),-INF,dtype=np.float32);startnow=np.full((T,V),-1,dtype=np.int16);margin2now=np.full((T,V),-INF,dtype=np.float32);start2now=np.full((T,V),-1,dtype=np.int16);predwidnow=np.full((T,V),-2,dtype=np.int16);predendnow=np.full((T,V),-1,dtype=np.int16);endstartnow=np.full((T,V),-1,dtype=np.int16)
 pref=np.empty(T+1,dtype=np.float32);acc=0.0;pref[0]=0.0
 for t in range(T):acc+=fcost[t];pref[t+1]=acc
 minend=np.full(T,INF,dtype=np.float32);minendwid=np.full(T,-1,dtype=np.int16);fprev=0.0;fhist=np.full(T,INF,dtype=np.float32);fillpred=np.int16(-2);fillpend=np.int16(-1)
 candstamp=np.zeros(S,dtype=np.int32);candlist=np.empty(S,dtype=np.int32)
 maxdepth=0
 for s in range(S):
  if depth[s]>maxdepth:maxdepth=depth[s]
 # Reuse double-buffered state arrays across frames. Allocating seven SxK
 # arrays per frame dominated decode time and produced no semantic benefit.
 ncost=np.full((S,K),INF,dtype=np.float32);nstart=np.full((S,K),-1,dtype=np.int16)
 nbase=np.full((S,K),INF,dtype=np.float32);npred=np.full((S,K),-3,dtype=np.int16);npend=np.full((S,K),-1,dtype=np.int16);nocc=np.zeros((S,K),dtype=np.int16);nrank=np.full((S,K),INF,dtype=np.float32)
 for t in range(T):
  ncost[:]=INF;nstart[:]=-1;nbase[:]=INF;npred[:]=-3;npend[:]=-1;nocc[:]=0;nrank[:]=INF
  candn=0;stamp=t+1
  ge=INF
  if t>0:ge=minend[t-1]
  base_start=fprev+exitp;ssrc=0
  if ge<base_start:base_start=ge;ssrc=1
  # self-loop within same acoustic endpoint state and same canonical phone.
  # Beam-pruned decoding must not scan the whole trie for extensions: retain
  # only active states and expand their explicit child lists.  Full-width
  # fallback scans are kept when pruning is disabled.
  if beamwidth>0:
   for ai in range(pnact):
    s=pactive[ai]
    ei=emap[s] if use_emap else s;ec=emi[ei,t]+occpen
    for q in range(K):
     if pstart[s,q]>=0 and pocc[s,q]<statecap*2:
      insert_hyp_contrast(ncost[s],nstart[s],nbase[s],npred[s],npend[s],nocc[s],nrank[s],pcost[s,q]+ec,pstart[s,q],pbase[s,q],ppred[s,q],ppend[s,q],pocc[s,q]+1,K,pref,t,rankmode)
      if candstamp[s]!=stamp:candlist[candn]=s;candn+=1;candstamp[s]=stamp
   for ai in range(pnact):
    pi=pactive[ai]
    for ci in range(childptr[pi],childptr[pi+1]):
     s=childflat[ci]
     ei=emap[s] if use_emap else s;base_ec=emi[ei,t]+occpen+advpen
     for q in range(K):
      if pstart[pi,q]<0:continue
      if depth[s]==depth[pi]:
       insert_hyp_contrast(ncost[s],nstart[s],nbase[s],npred[s],npend[s],nocc[s],nrank[s],pcost[pi,q]+base_ec,pstart[pi,q],pbase[pi,q],ppred[pi,q],ppend[pi,q],pocc[pi,q]+1,K,pref,t,rankmode)
       if candstamp[s]!=stamp:candlist[candn]=s;candn+=1;candstamp[s]=stamp
      else:
       rr=pocc[pi,q]
       if rr>maxr:rr=maxr
       closec=phcost[pi,rr]*pdurscale
       insert_hyp_contrast(ncost[s],nstart[s],nbase[s],npred[s],npend[s],nocc[s],nrank[s],pcost[pi,q]+closec+base_ec,pstart[pi,q],pbase[pi,q],ppred[pi,q],ppend[pi,q],1,K,pref,t,rankmode)
       if candstamp[s]!=stamp:candlist[candn]=s;candn+=1;candstamp[s]=stamp
  else:
   for s in range(S):
    ei=emap[s] if use_emap else s;ec=emi[ei,t]+occpen
    for q in range(K):
     if pstart[s,q]>=0 and pocc[s,q]<statecap*2:
      insert_hyp_contrast(ncost[s],nstart[s],nbase[s],npred[s],npend[s],nocc[s],nrank[s],pcost[s,q]+ec,pstart[s,q],pbase[s,q],ppred[s,q],ppend[s,q],pocc[s,q]+1,K,pref,t,rankmode)
      if candstamp[s]!=stamp:candlist[candn]=s;candn+=1;candstamp[s]=stamp
   for s in range(S):
    pi=pred[s]
    if pi>=0:
     ei=emap[s] if use_emap else s;base_ec=emi[ei,t]+occpen+advpen
     for q in range(K):
      if pstart[pi,q]<0:continue
      if depth[s]==depth[pi]:
       insert_hyp_contrast(ncost[s],nstart[s],nbase[s],npred[s],npend[s],nocc[s],nrank[s],pcost[pi,q]+base_ec,pstart[pi,q],pbase[pi,q],ppred[pi,q],ppend[pi,q],pocc[pi,q]+1,K,pref,t,rankmode)
       if candstamp[s]!=stamp:candlist[candn]=s;candn+=1;candstamp[s]=stamp
      else:
       rr=pocc[pi,q]
       if rr>maxr:rr=maxr
       closec=phcost[pi,rr]*pdurscale
       insert_hyp_contrast(ncost[s],nstart[s],nbase[s],npred[s],npend[s],nocc[s],nrank[s],pcost[pi,q]+closec+base_ec,pstart[pi,q],pbase[pi,q],ppred[pi,q],ppend[pi,q],1,K,pref,t,rankmode)
       if candstamp[s]!=stamp:candlist[candn]=s;candn+=1;candstamp[s]=stamp
  startpredid=np.int16(fillpred if ssrc==0 else minendwid[t-1] if t>0 else -2);startpend=np.int16(fillpend if ssrc==0 else t-1 if t>0 else -1)
  for si in range(len(startlist)):
   s=startlist[si]
   ei=emap[s] if use_emap else s;ec=emi[ei,t]+occpen
   insert_hyp_contrast(ncost[s],nstart[s],nbase[s],npred[s],npend[s],nocc[s],nrank[s],base_start+ec,t,base_start,startpredid,startpend,1,K,pref,t,rankmode)
   if candstamp[s]!=stamp:candlist[candn]=s;candn+=1;candstamp[s]=stamp
  fold=fprev;fc=fcost[t]+fp
  if ge+enter<fold:
   fnew=ge+enter+fc
   if t>0:fillpred=minendwid[t-1];fillpend=np.int16(t-1)
  else:fnew=fold+fc
  fprev=fnew;fhist[t]=fprev
  for z in range(len(termwid)):
   stt=termstate[z];w=termwid[z]
   for q in range(K):
    st=nstart[stt,q];raw0=ncost[stt,q]
    if st<0 or raw0>=INF/2:continue
    rr=nocc[stt,q]
    if rr>maxr:rr=maxr
    raw=raw0+phcost[stt,rr]*pdurscale
    ln=float(t-st+1)
    if ln<durmin[w] or ln>durmax[w]:continue
    zz=(ln-durmean[w])/max(durstd[w],1.0);dpen=durpen*zz*zz
    tr=0.0
    if lmscale!=0.0:
     pw=npred[stt,q]
     if pw==-2:tr=lmscale*unigram[w]
     elif pw>=0:
      besttr=lmscale*(lmrowconst[pw]-la-np.log(up[w]))
      for zi in range(inrowptr[w],inrowptr[w+1]):
       if inprev[zi]==pw and lmscale*incost[zi]<besttr:besttr=lmscale*incost[zi]
      tr=besttr
    cum=raw+tr+wiparr[w]+dpen
    marg=(pref[t+1]-pref[st])-(raw-nbase[stt,q])-wiparr[w]-dpen
    if cum<endnow[t,w]:endnow[t,w]=cum;predwidnow[t,w]=npred[stt,q];predendnow[t,w]=npend[stt,q];endstartnow[t,w]=st
    if marg>marginnow[t,w]:
     if startnow[t,w]!=st:margin2now[t,w]=marginnow[t,w];start2now[t,w]=startnow[t,w]
     marginnow[t,w]=marg;startnow[t,w]=st
    elif marg>margin2now[t,w] and startnow[t,w]!=st:margin2now[t,w]=marg;start2now[t,w]=st
  me=INF;mw=-1
  for w in range(V):
   if endnow[t,w]<me:me=endnow[t,w];mw=w
  minend[t]=me;minendwid[t]=mw
  if beamwidth>0:
   if depthbeam:
    dbest=np.full(maxdepth+1,INF,dtype=np.float32)
    for ai in range(candn):
     s=candlist[ai]
     for q in range(K):
      if nstart[s,q]>=0 and nrank[s,q]<dbest[depth[s]]:dbest[depth[s]]=nrank[s,q]
    for ai in range(candn):
     s=candlist[ai]
     for q in range(K):
      if nstart[s,q]>=0 and nrank[s,q]>dbest[depth[s]]+beamwidth:
       nstart[s,q]=-1;ncost[s,q]=INF
   else:
    bbest=INF
    for ai in range(candn):
     s=candlist[ai]
     for q in range(K):
      if nstart[s,q]>=0 and nrank[s,q]<bbest:bbest=nrank[s,q]
    blim=bbest+beamwidth
    for ai in range(candn):
     s=candlist[ai]
     for q in range(K):
      if nstart[s,q]>=0 and nrank[s,q]>blim:
       nstart[s,q]=-1;ncost[s,q]=INF
  nactive=np.empty(S,dtype=np.int32);nna=0
  for ai in range(candn):
   s=candlist[ai]
   has=False
   for q in range(K):
    if nstart[s,q]>=0:has=True
   if has:
    nactive[nna]=s;nna+=1
  pactive=nactive;pnact=nna
  tmpcost=pcost;pcost=ncost;ncost=tmpcost
  tmpstart=pstart;pstart=nstart;nstart=tmpstart
  tmpbase=pbase;pbase=nbase;nbase=tmpbase
  tmppred=ppred;ppred=npred;npred=tmppred
  tmppend=ppend;ppend=npend;npend=tmppend
  tmpocc=pocc;pocc=nocc;nocc=tmpocc
  tmprank=prank;prank=nrank;nrank=tmprank
 # Exact chain reconstruction using predecessor metadata captured at word start.
 final=fhist[T-1];fs=1;fw=-1;fv=INF
 for v in range(V):
  if endnow[T-1,v]<fv:fv=endnow[T-1,v];fw=v
 if fv<final:final=fv;fs=0
 events=[]
 if fs==1:
  w=fillpred;t=int(fillpend)
 else:
  w=fw;t=T-1
 steps=0
 while t>=0 and w>=0 and steps<V:
  steps+=1
  st=int(endstartnow[t,w])
  if st<0:break
  events.append((w,st,t))
  pw=int(predwidnow[t,w]);pe=int(predendnow[t,w])
  if pw<0 or pe<0:break
  w=pw;t=pe
 events.reverse()
 return fhist,endnow,marginnow,startnow,margin2now,start2now,minend,minendwid,predwidnow,predendnow,endstartnow,events,final


def decode_trie_multistart_contrast_phoneocc_fc(emi,fc,lex,lm,wip=20.0,fp=0.0,enter=0.0,exitp=0.0,lmscale=0.0,emap=None,advpen=0.0,occpen=0.0,durmean=None,durstd=None,durpen=0.0,durmin=None,durmax=None,K=2,statecap=24,phcost=None,pdurscale=0.25,beamwidth=0.0,depthbeam=0):
 V=len(lm['unigram']);row,prev,cost=incoming_csr(lm,V)
 if emap is None:em=np.arange(lex['nstates'],dtype=np.int64);use=False
 else:em=emap.astype(np.int64);use=True
 wiparr=np.full(V,float(wip),dtype=np.float32) if np.ndim(wip)==0 else np.asarray(wip,dtype=np.float32)
 if durmean is None:durmean=np.zeros(V,dtype=np.float32)
 if durstd is None:durstd=np.ones(V,dtype=np.float32)
 if durmin is None:durmin=np.zeros(V,dtype=np.float32)
 if durmax is None:durmax=np.full(V,10000.0,dtype=np.float32)
 if phcost is None:phcost=np.zeros((lex['nstates'],49),dtype=np.float32)
 pr=lex['pred'].astype(np.int64);nn=len(pr);valid=pr>=0
 cnt=np.bincount(pr[valid],minlength=nn)
 childptr=np.zeros(nn+1,dtype=np.int32);childptr[1:]=np.cumsum(cnt)
 childflat=np.empty(int(cnt.sum()),dtype=np.int32);pos=childptr[:-1].copy()
 for si in range(nn):
  pi=int(pr[si])
  if pi>=0:childflat[pos[pi]]=si;pos[pi]+=1
 startlist=np.where(lex['startflag'].astype(np.int64)>0)[0].astype(np.int32)
 return trie_beam_multistart_phoneocc_contrast(emi.astype(np.float32),fc.astype(np.float32),lex['cls'].astype(np.int64),pr,lex['startflag'].astype(np.int64),lex['termstate'].astype(np.int64),lex['termwid'].astype(np.int64),row,prev,cost,lm['rowconst'].astype(np.float32),lm['up'].astype(np.float32),float(lm['alpha']),lm['unigram'].astype(np.float32),float(lmscale),wiparr,float(fp),float(enter),float(exitp),em.astype(np.int64),use,float(advpen),float(occpen),np.asarray(durmean,dtype=np.float32),np.asarray(durstd,dtype=np.float32),float(durpen),np.asarray(durmin,dtype=np.float32),np.asarray(durmax,dtype=np.float32),int(K),int(statecap),lex['depth'].astype(np.int64),np.asarray(phcost,dtype=np.float32),float(pdurscale),float(beamwidth),childptr,childflat,startlist,int(depthbeam),int(os.environ.get("RANKMODE","0")))
