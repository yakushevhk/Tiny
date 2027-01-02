# Research prototype: flat explicit continuous lexicon beam with Gaussian emissions,
# optional filler loop, and unigram lexical transition costs. This is not the final runtime;
# it tests whether compositional explicit decoding can replace per-keyword rescans.
import sys,json,pickle,collections,re,math,time,os
import numpy as np
from numba import njit,prange
sys.path.insert(0,'/tmp')
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import anti_lexicon_lib as AL
import build_teacher_rules as B
from build_rule_artifacts import readwav
from build_fleurs_phone_rules import load_entries
from test_boundary_shift_oracle import load_model,make_builder

def norm(s):return re.findall('[а-яё]+',s.casefold())
@njit(parallel=True,cache=True)
def emissions_parallel(Z,cls,typ,mu,ivar,logn,w,pmu,pivar,plogn,pw):
 S=len(cls);T=len(Z);out=np.empty((S,T),dtype=np.float32)
 for s in prange(S):
  k=cls[s]
  for t in range(T):
   if typ[s]==0:out[s,t]=AL.classcost(Z[t],mu,ivar,logn,w,k)
   else:out[s,t]=AL.classcost(Z[t],pmu,pivar,plogn,pw,k)
 return out
@njit(cache=True)
def fillcost_local(z,mu,ivar,logn,logw):
 best=1e30
 for q in range(mu.shape[0]):
  c=0.0
  for d in range(z.shape[0]):
   x=z[d]-mu[q,d];c+=x*x*ivar[q,d];c+=logn[q,d]
  c=0.5*c-logw[q]
  if c<best:best=c
 return best
@njit(cache=True)
def filler_frames(Z,fmu,fivar,flogn,fw):
 T=len(Z);out=np.empty(T,dtype=np.float32)
 for t in range(T):out[t]=fillcost_local(Z[t],fmu,fivar,flogn,fw)
 return out

@njit(cache=True)
def fillcost_lse_local(z,mu,ivar,logn,logw):
 best=1e30
 for q in range(mu.shape[0]):
  c=0.0
  for d in range(z.shape[0]):
   x=z[d]-mu[q,d];c+=x*x*ivar[q,d];c+=logn[q,d]
  c=0.5*c-logw[q]
  if c<best:best=c
 total=0.0
 for q in range(mu.shape[0]):
  c=0.0
  for d in range(z.shape[0]):
   x=z[d]-mu[q,d];c+=x*x*ivar[q,d];c+=logn[q,d]
  c=0.5*c-logw[q]
  total+=np.exp(best-c)
 return best-np.log(total)

@njit(cache=True)
def filler_frames_lse(Z,fmu,fivar,flogn,fw):
 T=len(Z);out=np.empty(T,dtype=np.float32)
 for t in range(T):out[t]=fillcost_lse_local(Z[t],fmu,fivar,flogn,fw)
 return out

def build_lexicon(vocab,entries,model,pmf,per=2):
 # Keep evenly spaced explicit phases (for per=2: first and last). This reduces the
 # minimum word duration versus the three-phase chain without discarding edge states.
 names=set(model['names']);ni={k:i for i,k in enumerate(model['names'])};nph=model['nphases'];pnames=pmf['names'];pni={k:i for i,k in enumerate(pnames)}
 cls=[];typ=[];wid=[];pos=[];depth=[];starts=[];ends=[];lens=[];missing={}
 for wi,w in enumerate(vocab):
  phones=[p.casefold() for p in entries[w]];st=len(cls);starts.append(st);miss=0;dep=0
  for u,p in enumerate(phones):
   bk=('<w>' if u==0 else phones[u-1])+'|'+p+'|'+('</w>' if u+1==len(phones) else phones[u+1]);nn=nph.get(bk,3)
   qs=sorted(set(int(round(x)) for x in np.linspace(0,nn-1,min(per,nn))))
   keys=[bk+'#p'+str(q) for q in qs]
   # Pseudo-phone unknown-speech units must use the context-marginalized
   # phone backoff even if an isolated triphone happens to exist.
   force_backoff=w.startswith('<ph_')
   forcemode=os.environ.get('FORCEBACKOFF','exact')
   boundary_back=os.environ.get('BOUNDBACK','0')=='1' and len(phones)>0
   # Word-boundary exact units encode a pause/utterance edge. In continuous
   # speech that edge is usually cross-word context instead, so optionally use
   # the known inner side at word edges: right-context for initial phones and
   # left-context for final phones. Single-phone words fall back to the fully
   # marginalized phone because neither cross-word side is fixed locally.
   edge_initial=boundary_back and u==0
   edge_final=boundary_back and u+1==len(phones)
   exact_allowed=not (boundary_back and (edge_initial or edge_final))
   if (not force_backoff) and forcemode=='exact' and exact_allowed and all(k in ni for k in keys):
    for k in keys:cls.append(ni[k]);typ.append(0);wid.append(wi);pos.append(u);depth.append(dep);dep+=1
   else:
    # Explicit context backoff: unseen triphones use one-sided continuous-context
    # Gaussian classes when available, then the fully marginalized phone model.
    used=False
    if (not force_backoff) and forcemode in ('exact','one'):
     l='<w>' if u==0 else phones[u-1];r='</w>' if u+1==len(phones) else phones[u+1]
     if boundary_back and edge_initial and edge_final:cand=[]
     elif boundary_back and edge_initial:cand=[f'R|{p}|{r}']
     elif boundary_back and edge_final:cand=[f'L|{l}|{p}']
     else:cand=[f'R|{p}|{r}',f'L|{l}|{p}'] if os.environ.get('ONEMODE','right')=='right' else [f'L|{l}|{p}',f'R|{p}|{r}']
     for basek in cand:
      nn2=nph.get(basek,0)
      if nn2<=0:continue
      qs1=sorted(set(int(round(x)) for x in np.linspace(0,nn2-1,min(per,nn2))));keys1=[basek+'#p'+str(q) for q in qs1]
      if keys1 and all(k in ni for k in keys1):
       for k in keys1:cls.append(ni[k]);typ.append(0);wid.append(wi);pos.append(u);depth.append(dep);dep+=1
       used=True;break
    if not used:
     pkeys=sorted([k for k in pnames if k.startswith(p+'#p')],key=lambda x:int(x.rsplit('#p',1)[1]))
     if not pkeys:continue
     qs2=sorted(set(int(round(x)) for x in np.linspace(0,len(pkeys)-1,min(per,len(pkeys)))))
     bt=2 if force_backoff else 1
     for k in (pkeys[q] for q in qs2):cls.append(pni[k]);typ.append(bt);wid.append(wi);pos.append(u);depth.append(dep);dep+=1
     miss+=1
  ends.append(len(cls)-1);lens.append(len(cls)-st);missing[w]=miss
 arr=lambda x,dtype=np.int32:np.array(x,dtype=dtype)
 return {'cls':arr(cls),'typ':arr(typ),'wid':arr(wid),'start':arr(starts),'end':arr(ends),'lens':arr(lens),'depth':arr(depth),'missing':missing,'nstates':len(cls)}

def emissions_lexicon(Z,lex,*args):
 # Exact triphone classes and marginalized phone-backoff classes use overlapping
 # numeric indices into different Gaussian inventories. They therefore must be
 # deduplicated by (type,class), never by class alone; likewise intentional
 # pseudo-phone backoff (typ=2) must remain distinct from missing-context lexical
 # backoff (typ=1) so explicit backoff penalties apply to the intended path.
 key=lex['cls'].astype(np.int64)*(int(lex['typ'].max())+1)+lex['typ'].astype(np.int64)
 ukey,first=np.unique(key,return_index=True)
 u=lex['cls'][first];typu=lex['typ'][first]
 inv=np.searchsorted(ukey,key)
 return emissions_parallel(Z,u,typu,*args),inv.astype(np.int32)

def decode(Z,lex,emi,fcost,uni,wip=0.0,fp=0.0,enter=0.0,exitp=0.0,skip=1e30,emap=None,advpen=0.0):
 S=lex['nstates'];T=len(Z);INF=1e30
 cls=lex['cls'];wid=lex['wid'];starts=lex['start'];ends=lex['end'];startmask=np.zeros(S,dtype=bool);startmask[starts]=True
 endmask=np.zeros(S,dtype=bool);endmask[ends]=True;depth=lex.get('depth',np.zeros(S,dtype=np.int32))
 word_of_start={int(s):i for i,s in enumerate(starts)}
 prevp=np.full(S,INF,dtype=np.float32);fprev=0.0
 bp=np.zeros((T,S),dtype=np.uint8);fwill=np.zeros(T,dtype=np.uint8);gsrc=np.zeros(T,dtype=np.int32);startsrc=np.zeros(T,dtype=np.uint8)
 gend=np.full(T,INF,dtype=np.float32);score_end=np.full(T,INF,dtype=np.float32)
 for t in range(T):
  # end/filler scores before frame t
  if t==0:
   base=fprev+exitp;ssrc=0
  else:
   ge=gend[t-1];base=fprev+exitp;ssrc=0
   if ge<base:base=ge;ssrc=1
  ec=emi[:,t] if emap is None else emi[emap,t];newp=prevp+ec
  # advance within each flat word chain. Because chains are contiguous, previous state is valid unless current is start.
  adv=np.roll(prevp,1)+ec+advpen
  adv[startmask]=INF
  better=adv<newp;newp[better]=adv[better];bp[t,better]=1
  if skip<1e29:
   adv2=np.roll(prevp,2)+ec+skip+2.0*advpen
   adv2[depth<2]=INF
   better2=adv2<newp;newp[better2]=adv2[better2];bp[t,better2]=3
  # explicit word start after filler or best ended word; unigram lexical cost is explicit.
  stcost=base+wip+uni
  for wi,st in enumerate(starts):
   val=stcost[wi]+ec[st]
   if val<newp[st]:newp[st]=val;bp[t,st]=2
  startsrc[t]=ssrc
  # filler loop/end transition
  fold=fprev;fc=float(fcost[t]+fp)
  ge=gend[t-1] if t>0 else INF
  if ge+enter<fold:fnew=ge+enter+fc;fwill[t]=1
  else:fnew=fold+fc;fwill[t]=0
  fprev=fnew
  # best word end after this frame
  vals=newp[endmask];ai=int(np.argmin(vals));idx=np.flatnonzero(endmask)[ai];gend[t]=newp[idx];gsrc[t]=idx
  prevp=newp
 final=float(fprev);fs=1;gi=int(np.argmin(gend))
 if gend[gi]<final:final=float(gend[gi]);fs=0
 # Backtrace best path. filler=1 means currently in filler state; otherwise state index.
 events=[];t=T-1 if fs else gi;state=-1 if fs else gsrc[gi];infiller=bool(fs)
 while t>=0:
  if infiller:
   if fwill[t]==0 or t==0:
    t-=1
    if t<0:break
    continue
   # filler was entered immediately after the best end at t-1
   infiller=False
   if t<=0:break
   state=int(gsrc[t-1]);t-=1
   continue
  # word state
  w=int(wid[state]);endt=t;states=[]
  while t>=0:
   states.append(state)
   b=bp[t,state]
   if b==0:
    t-=1
    if t<0:break
    continue
   if b==1:
    state-=1;t-=1
    if t<0:break
    continue
   if b==3:
    state-=2;t-=1
    if state<0 or t<0:break
    continue
   # explicit word start at this frame after consuming it; move to predecessor at t-1
   startt=t
   events.append((w,max(0,startt),endt))
   t-=1
   if t<0:break
   if startsrc[min(t+1,T-1)]==0:infiller=True
   else:state=int(gsrc[t])
   break
  if len(states)>2000:break
 events.reverse();return {'score':final,'events':events,'gend':gend,'final_source':fs}

def main(limit=4):
 t0=time.time();entries=load_entries();model,pmf,a=load_model('/tmp/triphone-gaussian-hiddenflux22-16-adapttrain.pkl')
 anti=pickle.load(open('/tmp/antilexicon-costnorm-hiddenflux22-minfreq5.pkl','rb'))['stats'].keys();targets=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'].keys()
 vocab=sorted((set(anti)|set(targets))&set(entries));print('vocab',len(vocab),flush=True)
 lex=build_lexicon(vocab,entries,model,pmf);print('states',lex['nstates'],'meanlen',np.mean(lex['lens']),flush=True)
 # unigram NLL from adaptation transcript; floor unseen.
 uniC=collections.Counter()
 for line in open('/tmp/tiny-fleurs-teacher-traces-upstream/beam1/fulltrain/index.jsonl'):uniC.update(norm(json.loads(line)['normalized_text']))
 N=sum(uniC.values());V=len(uniC)+1;uni=np.array([-math.log((uniC[w]+1)/(N+V)) for w in vocab],dtype=np.float32)
 fm=pickle.load(open('/tmp/fleurs-phonebackoff-cross22-low35-filler.pkl','rb'));fargs=(fm['means'].astype(np.float32),(1/np.maximum(fm['variances'].astype(np.float32),1e-5)).astype(np.float32),np.log(np.maximum(fm['variances'].astype(np.float32),1e-5)).astype(np.float32),fm['log_weights'].astype(np.float32))
 rows=[]
 for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl'):
  r=json.loads(x)
  if r['split']=='validation':rows.append(r)
 traces={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
 for r in rows[:limit]:
  base,ta,tb=B.uv_detail(readwav(r['path']),'uv','cep-energy',trim_rel=0.02,trim_pad=6);pad=np.pad(base,((6,6),(0,0)),mode='edge');Z=np.stack([np.concatenate([pad[i+j] for j in range(13)]) for i in range(len(base))],axis=0).astype(np.float32)
  te=time.time();emi=emissions_parallel(Z,lex['cls'],lex['typ'],*a);fc=filler_frames(Z,*fargs);print(r['id'],'emission sec',time.time()-te,'shape',emi.shape,flush=True)
  for wip,fp in [(0,0),(10,5),(20,10)]:
   out=decode(Z,lex,emi,fc,uni,wip=wip,fp=fp);words=[vocab[w] for w,a,b in out['events']];print('wip fp',wip,fp,'score',out['score'],'words',' '.join(words[:40]),'events',len(words),'ref',traces[r['id']]['normalized_text'][:160],flush=True)
if __name__=='__main__':main()
