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
  if keys and all(k in ni for k in keys):use=[(ni[k],0) for k in keys]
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

@njit(cache=True)
def trie_beam(emi,fcost,lexcls,pred,startflag,termstate,termwid,inrowptr,inprev,incost,lmrowconst,up,alpha,unigram,wiparr,fp,enter,exitp,lmscale,emap,use_emap,advpen):
 # startsrow/endsrow are incoming sparse-LM edge CSR arrays keyed by next word.
 S=len(lexcls);T=len(fcost);V=len(unigram);INF=1e30
 prevp=np.full(S,INF,dtype=np.float32);curstart=np.full(S,-1,dtype=np.int16)
 endnow=np.full((T,V),INF,dtype=np.float32)
 fprev=0.0;fhist=np.full(T,INF,dtype=np.float32);la=np.log(alpha)
 for t in range(T):
  newp=np.empty(S,dtype=np.float32);newstart=np.empty(S,dtype=np.int16)
  # filler history before lexical start
  ge=INF
  if t>0:
   for v in range(V):
    if endnow[t-1,v]<ge:ge=endnow[t-1,v]
  base_start=fprev+exitp
  if ge<base_start:base_start=ge
  # acoustic self loops
  for s in range(S):
   ei=emap[s] if use_emap else s;ec=emi[ei,t]
   newp[s]=prevp[s]+ec;newstart[s]=curstart[s]
  # deterministic trie/prefix advancement
  for s in range(S):
   pi=pred[s]
   if pi>=0:
    ei=emap[s] if use_emap else s;val=prevp[pi]+emi[ei,t]+advpen
    if val<newp[s]:newp[s]=val;newstart[s]=curstart[pi]
  # external word starts into depth-1 first states; word-dependent cost deferred to terminal
  for s in range(S):
   if startflag[s]:
    ei=emap[s] if use_emap else s;val=base_start+wiparr[0]+emi[ei,t]
    if val<newp[s]:newp[s]=val;newstart[s]=t
  # filler advance after lexical ends
  fold=fprev;fc=fcost[t]+fp
  if ge+enter<fold:fnew=ge+enter+fc
  else:fnew=fold+fc
  fprev=fnew;fhist[t]=fprev
  # terminal outputs. For each terminal word reconstruct transition cost at the
  # acoustic word-start frame using previous ended words/filler and sparse bigrams.
  for q in range(len(termwid)):
   stt=termstate[q];w=termwid[q];raw=newp[stt];st=newstart[stt]
   if raw>=INF/2 or st<0:continue
   if st==0:tr=0.0
   else:
    # fallback/backoff transition from best predecessor row
    bb=INF;bp=0
    for v in range(V):
     pc=endnow[st-1,v]+lmscale*lmrowconst[v]
     if pc<bb:bb=pc;bp=v
    best=bb-lmscale*la-lmscale*np.log(up[w])
    # filler can start a word with explicit unigram cost
    fb=fhist[st-1]+exitp+lmscale*unigram[w]
    if fb<best:best=fb
    # explicit incoming bigram edges prev -> w
    for z in range(inrowptr[w],inrowptr[w+1]):
     pv=inprev[z];pc=endnow[st-1,pv]+lmscale*incost[z]
     if pc<best:best=pc
    tr=best
   endnow[t,w]=raw+tr
  prevp=newp;curstart=newstart
 return fhist,endnow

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
 
def decode_trie_fc(emi,fc,lex,lm,wip=20.0,fp=0.0,enter=0.0,exitp=0.0,lmscale=1.0,advpen=0.0,emap=None):
 V=len(lm['unigram']);row,prev,cost=incoming_csr(lm,V)
 if emap is None:em=np.arange(lex['nstates'],dtype=np.int64);use=False
 else:em=emap.astype(np.int64);use=True
 wiparr=np.full(V,float(wip),dtype=np.float32) if np.ndim(wip)==0 else np.asarray(wip,dtype=np.float32)
 return trie_beam(emi.astype(np.float32),fc.astype(np.float32),lex['cls'].astype(np.int64),lex['pred'].astype(np.int64),lex['startflag'].astype(np.int64),lex['termstate'].astype(np.int64),lex['termwid'].astype(np.int64),row,prev,cost,lm['rowconst'].astype(np.float32),lm['up'].astype(np.float32),float(lm['alpha']),lm['unigram'].astype(np.float32),wiparr,float(fp),float(enter),float(exitp),float(lmscale),em.astype(np.int64),use,float(advpen))
