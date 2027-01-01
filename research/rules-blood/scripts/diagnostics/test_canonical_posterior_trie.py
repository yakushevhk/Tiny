import sys,os,time,pickle,numpy as np
from numba import njit
sys.path.insert(0,'/tmp');os.environ.setdefault('BOUNDBACK','1')
import row_duration_scan_lib
import probe_boundback_scan as pb
from trie_beam_fast_lib import decode_trie_multistart_contrast_phoneocc_fc,decode_trie_fc,decode_trie_phoneocc_fc
from scanword_duration_explicit_lib import duration_cost_matrix,robust_duration_cost_matrix
from test_posterior_scan_row0 import posterior_scores
from exact_context_utils import center_marginal

def build_canonical_trie(vocab,entries,per=2):
 nodes={():0};phone=[''];parent=[-1];depthd=[0];terminal=[[]];children=[[]];wi={w:i for i,w in enumerate(vocab)}
 for w in vocab:
  if w not in entries:continue
  rawent=entries[w]
  if rawent and isinstance(rawent[0],(list,tuple)):allpp=rawent
  else:allpp=[rawent]
  for rawpp in allpp:
   pp=[str(p).casefold() for p in rawpp]
   if not pp:continue
   path=[]
   for u,p in enumerate(pp):
    path.append(p);tup=tuple(path)
    if tup not in nodes:
     nodes[tup]=len(nodes);phone.append(p);parent.append(nodes[tuple(path[:-1])]);depthd.append(u+1);terminal.append([]);children.append([])
     if path[:-1]:children[nodes[tuple(path[:-1])]].append(nodes[tup])
   terminal[nodes[tuple(pp)]].append(wi[w])
 cls=[];typ=[];node=[];phase=[];pred=[];startflag=[];termwid=[];termstate=[];center=[]
 laststate={};noderanges={}
 for nid in range(1,len(nodes)):
  p=phone[nid];dep=depthd[nid]
  loc=[]
  for q in range(per):
   st=len(cls);loc.append(st);cls.append(st);typ.append(0);node.append(nid);phase.append(q);center.append(p)
   if q==0:
    pred.append(-2 if dep==1 else laststate[parent[nid]])
    startflag.append(1 if dep==1 else 0)
   else:
    pred.append(st-1);startflag.append(0)
  laststate[nid]=loc[-1];noderanges[nid]=loc
 for nid,ws in enumerate(terminal):
  if nid in laststate:
   for wid in ws:termwid.append(wid);termstate.append(laststate[nid])
 arr=lambda x,d=np.int32:np.array(x,dtype=d)
 return {'noderanges':noderanges,'cls':arr(cls),'typ':arr(typ),'node':arr(node),'phase':arr(phase),'pred':arr(pred),'startflag':arr(startflag),'termwid':arr(termwid),'termstate':arr(termstate),'depth':arr([depthd[n] for n in node]),'nstates':len(cls),'nnodes':len(nodes),'center':center,'entries':len(vocab),'nodeparent':arr(parent),'nodephone':phone,'nodechildren':children,'nodeterminal':terminal}

def merge_long_posterior(P,names):
 # Length-marked consonants are trained as acoustic variants, but the explicit
 # pronunciation lexicon generally uses the unmarked canonical phone. Treat the
 # marked/unmarked variants as one deterministic lexical class by max-pooling
 # their calibrated discriminative scores. This is an explicit evidence merge,
 # not a neural layer.
 keys=[];idx=[]
 for n in names:
  k=str(n).replace('ː','')
  if k not in keys:keys.append(k)
  idx.append(keys.index(k))
 out=np.full((P.shape[0],len(keys)),-1e9,dtype=np.float32)
 for j,k in enumerate(idx):out[:,k]=np.maximum(out[:,k],P[:,j])
 return out,keys

def _closest_phase(av,want):
 return min(av,key=lambda z:abs(z[0]-want))[1]

def exact_trie_emissions(Pex,namesex,Pmarg,namesmarg,lex,per,beta):
 # Deterministic internal exact-context bridge: inside a long word both the
 # left phone and a unique unambiguous right continuation are known from the
 # lexicon. Word-edge contexts remain marginalized because the cross-word
 # neighbor is unknown to a causal runtime. The interpolated cost is the same
 # controlled exact-context ratio used in forced alignment, not a new neural
 # model.
 ex={}
 for j,n in enumerate(namesex):
  n=str(n)
  if '|' not in n or '#p' not in n:continue
  base,qq=n.rsplit('#p',1)
  try:q=int(qq);l,c,r=base.split('|')
  except Exception:continue
  ex.setdefault((l,c,r),[]).append((q,j))
 marg={}
 for j,n in enumerate(namesmarg):
  n=str(n)
  if '#p' in n:
   c,qq=n.rsplit('#p',1)
   try:q=int(qq)
   except Exception:continue
  else:c=n;q=0
  marg.setdefault(c,[]).append((q,j))
 trie_nph=max(1,int(max(lex['phase']))+1)
 rowdefs=[];rowid={};emap=[];nexact=0;nmiss=0
 for st,p in enumerate(lex['center']):
  av=sorted(marg.get(p,[]))
  if not av:emap.append(0);continue
  maxq=max(q for q,j in av);q=int(round((float(lex['phase'][st])/max(1,trie_nph-1))*maxq))
  mj=_closest_phase(av,q)
  nid=int(lex['node'][st]);dep=int(lex['depth'][st]);ej=-1
  children=lex['nodechildren'][nid] if nid<len(lex['nodechildren']) else []
  terminal=lex['nodeterminal'][nid] if nid<len(lex['nodeterminal']) else []
  if dep>=2 and len(children)==1 and not terminal:
   par=int(lex['nodeparent'][nid]);ch=int(children[0])
   if par>=0 and ch>=0:
    key=(str(lex['nodephone'][par]),str(p),str(lex['nodephone'][ch]))
    avx=sorted(ex.get(key,[]))
    if avx:
     maxqx=max(xq for xq,j in avx);qx=int(round((float(lex['phase'][st])/max(1,trie_nph-1))*maxqx))
     ej=_closest_phase(avx,qx);nexact+=1
    else:nmiss+=1
  rk=(ej,mj)
  if rk not in rowid:
   rowid[rk]=len(rowdefs);rowdefs.append(rk)
  emap.append(rowid[rk])
 R=len(rowdefs);T=Pex.shape[0]
 out=np.zeros((R,T),dtype=np.float32)
 for r,(ej,mj) in enumerate(rowdefs):
  mv=Pmarg[:,mj].astype(np.float32)
  if ej<0:out[r]=-mv
  else:
   xv=Pex[:,ej].astype(np.float32)
   out[r]=(-mv-float(beta)*(xv-mv)).astype(np.float32)
 return out,np.array(emap,dtype=np.int64),{'rows':R,'exactstates':nexact,'missingexact':nmiss,'beta':float(beta)}

def posterior_phone_fallback(p,by):
 # Some explicit lexical affricates are written without the length mark while
 # the supervised continuous posterior only contains the long affricate allophone
 # (or vice versa). Exact class membership wins; length folding is only a fallback,
 # never a silent remapping to an unrelated first emission column.
 if p in by:return p
 if str(p).endswith('ː') and str(p)[:-1] in by:return str(p)[:-1]
 if (str(p)+'ː') in by:return str(p)+'ː'
 return p

def posterior_trie_inputs(Z,lex,model,prior=1.5,phaseaware=False):
 P0=posterior_scores(Z,model);names0=list(model['names'])
 exactmodel=any('|' in str(n) for n in names0)
 exacttrie=exactmodel and os.environ.get('EXACTTRIE','0')!='0'
 if exactmodel:P,names=center_marginal(P0,names0)
 else:P,names=P0,names0
 if os.environ.get('MERGELONG','0')!='0':P,names=merge_long_posterior(P,names)
 pi={p:i for i,p in enumerate(names)}
 if phaseaware and any('#p' in n for n in names):
  # first state uses p0; final endpoint uses the maximum available canonical phase for that phone.
  by={}
  for n in names:
   if '#p' in n:
    c,q=n.rsplit('#p',1);by.setdefault(c,[]).append((int(q),n))
  if '<filler>' in pi:by.setdefault('<filler>',[(0,'<filler>')])
  if '<filler_high>' in pi:by.setdefault('<filler_high>',[(0,'<filler_high>')])
  inds=[];missing=[];trie_nph=max(1,int(max(lex['phase']))+1)
  for st,p in enumerate(lex['center']):
   pk=posterior_phone_fallback(p,by);av=by.get(pk,[])
   if av:
    maxq=max(x[0] for x in av);nph=trie_nph
    q=int(round((float(lex['phase'][st])/max(1,nph-1))*maxq))
    hit=min(av,key=lambda z:abs(z[0]-q))[1];inds.append(pi[hit])
   else:inds.append(-1);missing.append(p)
 else:
  inds=[pi.get(posterior_phone_fallback(p,pi),-1) for p in lex['center']]
 if exacttrie:
  base,emap,xmeta=exact_trie_emissions(P0,names0,P,names,lex,int(max(lex['phase']))+1,float(os.environ.get('CTXBETA','0.25')))
  print('exacttrie meta',xmeta)
  # exact_trie_emissions already returns state-indexed rows, so bypass the
  # generic posterior-column compaction below.
  if os.environ.get('EGATE','0')!='0':
   e=Z[:,43].astype(np.float32);rr=np.zeros_like(e)
   for t in range(len(e)):
    aa=max(0,t-5);bb=min(len(e),t+6);rr[t]=e[aa:bb].max()-e[aa:bb].min()
   ww=np.clip((rr-0.2)/0.4,0,1).astype(np.float32)
  else:ww=np.ones(len(Z),dtype=np.float32)
  emi=base-float(prior)*ww[None,:]
  free=(-P.max(axis=1)).astype(np.float32)
  return emi,emap,free,P,ww
 u=sorted(set(x for x in inds if x>=0));rem={x:i for i,x in enumerate(u)}
 base=(-P[:,u]).astype(np.float32)
 if any(x<0 for x in inds):
  base=np.concatenate([base,np.full((len(base),1),20.0,dtype=np.float32)],axis=1)
  missingcol=len(u)
 else:missingcol=None
 cbscale=float(os.environ.get('CBIAS','0'))
 if cbscale!=0:
  cnts=pickle.load(open(os.environ.get('CLASSCOUNTS','/tmp/phonephase-counts.pkl'),'rb'))
  cc=np.array([cnts.get(names[x],1) for x in u],dtype=np.float64)
  freq=cc/cc.sum();bcost=-np.log(freq);bcost=bcost-bcost.mean()
  base=base+cbscale*bcost[None,:].astype(np.float32)
 base=base.T.copy()
 if os.environ.get('EGATE','0')!='0':
  e=Z[:,43].astype(np.float32);rr=np.zeros_like(e)
  for t in range(len(e)):
   aa=max(0,t-5);bb=min(len(e),t+6);rr[t]=e[aa:bb].max()-e[aa:bb].min()
  ww=np.clip((rr-0.2)/0.4,0,1).astype(np.float32)
 else:ww=np.ones(len(Z),dtype=np.float32)
 emi=base-float(prior)*ww[None,:]
 emap=np.array([rem[x] if x>=0 else missingcol for x in inds],dtype=np.int64)
 free=(-P.max(axis=1)).astype(np.float32)
 return emi,emap,free,P,ww



@njit(cache=True)
def _constrained_free_loop_numba(emi,pc,per,maxr):
 R,T=emi.shape;NP=pc.shape[0];INF=1e20
 cost=np.full(R,INF,dtype=np.float32);occ=np.zeros(R,dtype=np.int16)
 for ip in range(NP):
  z=ip*per;cost[z]=emi[z,0];occ[z]=1
 cum=np.zeros(T,dtype=np.float32)
 for t in range(T):
  if t:
   new=np.full(R,INF,dtype=np.float32);no=np.zeros(R,dtype=np.int16)
   for z in range(R):
    ec=emi[z,t]
    if cost[z]<INF/2 and cost[z]+ec<new[z]:new[z]=cost[z]+ec;no[z]=occ[z]+1
    if z%per and cost[z-1]<INF/2 and cost[z-1]+ec<new[z]:new[z]=cost[z-1]+ec;no[z]=occ[z-1]+1
   close=INF
   for ip in range(NP):
    z=ip*per+per-1
    if cost[z]<INF/2:
     rr=int(occ[z])
     if rr>maxr:rr=maxr
     v=cost[z]+pc[ip,rr]
     if v<close:close=v
   for ip in range(NP):
    z=ip*per;v=close+emi[z,t]
    if v<new[z]:new[z]=v;no[z]=1
   cost=new;occ=no
  cum[t]=float(np.min(cost))
 return cum


@njit(cache=True)
def _constrained_free_loop_phono_numba(emi,pc,tr,per,maxr):
 R,T=emi.shape;NP=pc.shape[0];INF=1e20
 cost=np.full(R,INF,dtype=np.float32);occ=np.zeros(R,dtype=np.int16)
 for ip in range(NP):
  z=ip*per;cost[z]=emi[z,0];occ[z]=1
 cum=np.zeros(T,dtype=np.float32);cum[0]=np.min(cost)
 for t in range(1,T):
  new=np.full(R,INF,dtype=np.float32);no=np.zeros(R,dtype=np.int16)
  for z in range(R):
   ec=emi[z,t]
   if cost[z]<INF/2 and cost[z]+ec<new[z]:new[z]=cost[z]+ec;no[z]=occ[z]+1
   if z%per and cost[z-1]<INF/2 and cost[z-1]+ec<new[z]:new[z]=cost[z-1]+ec;no[z]=occ[z-1]+1
  close=np.full(NP,INF,dtype=np.float32)
  for ip in range(NP):
   z=ip*per+per-1
   if cost[z]<INF/2:
    rr=int(occ[z])
    if rr>maxr:rr=maxr
    close[ip]=cost[z]+pc[ip,rr]
  for jp in range(NP):
   best=INF
   for ip in range(NP):
    v=close[ip]+tr[ip,jp]
    if v<best:best=v
   z=jp*per;v=best+emi[z,t]
   if v<new[z]:new[z]=v;no[z]=1
  cost=new;occ=no;cum[t]=float(np.min(cost))
 return cum

def constrained_free_loop(P,names,prior,ww,per=3,pdurscale=1.0,coef=0.5,trscale=0.0):
 # Duration-constrained free-phone background. Unlike max-frame posterior,
 # this path must advance through explicit phone phases and close empirical
 # phone occupancies before switching phones. It is still speaker-independent
 # explicit DSP/posterior computation, not a neural runtime.
 by={}
 for i,n in enumerate(names):
  if '#p' in n:
   c,q=n.rsplit('#p',1)
   try:q=int(q)
   except Exception:continue
  else:c=n;q=0
  by.setdefault(c,[]).append((q,i))
 phones=sorted(by);per=max(1,int(per));R=len(phones)*per;T=P.shape[0]
 rem=np.zeros(R,dtype=np.int64);phid=np.zeros(R,dtype=np.int64);phnum=[]
 for ip,p in enumerate(phones):
  av=sorted(by[p]);maxq=max(q for q,i in av);phnum.append(p)
  for q in range(per):
   want=int(round((q/max(1,per-1))*maxq)) if per>1 else 0
   qq,oi=min(av,key=lambda z:abs(z[0]-want));z=ip*per+q;rem[z]=oi;phid[z]=ip
 emi=(-P[:,rem]).astype(np.float32).T.copy()
 if prior!=0:emi=emi-float(prior)*ww[None,:]
 maxr=48;pc=np.zeros((len(phones),maxr+1),dtype=np.float32)
 for ip,ph in enumerate(phones):pc[ip]=robust_duration_cost_matrix([ph],pb.g['durstats'],maxr,coef)[0]
 if trscale!=0:
  import loop_weighted_phonot_lib as wpl
  NP=len(phones);tr=np.full((NP,NP),10.0,dtype=np.float32)
  for i,a in enumerate(phones):
   for j,b in enumerate(phones):
    if i!=j and a in wpl.PI and b in wpl.PI:tr[i,j]=float(trscale)*wpl.TRCOST[wpl.PI[a],wpl.PI[b]]
    elif i==j:tr[i,j]=np.inf
  cum=_constrained_free_loop_phono_numba(emi,pc*pdurscale,tr,per,maxr)
 else:cum=_constrained_free_loop_numba(emi,pc*pdurscale,per,maxr)
 inc=np.r_[cum[0],np.diff(cum)].astype(np.float32)
 return inc,cum

def blank_posterior_costs(Z,model):
 X=model['scaler'].transform(Z.astype(np.float32));X=model['input_pca'].transform(X);Q=model['poly'].transform(X).astype(np.float64);Q=np.concatenate([Q,np.ones((len(Q),1))],axis=1)
 z=((Q@model['coef'])-model['mean'])/model['std']*float(model.get('logit_alpha',model.get('logsoftmax_alpha',1.0)))
 return np.logaddexp(0,-z).astype(np.float32)

def explicit_final_affricate_variants(pp):
 # Russian final affricates have explicit voiced/devoiced realizations in the
 # teacher-observed speech. Keep both as deterministic pronunciation variants;
 # the acoustic decoder must still choose between them frame-by-frame.
 out=[list(pp)]
 if pp:
  last=str(pp[-1])
  if last=='tʂ':
   v=list(pp);v[-1]='dʐː';out.append(v)
  elif last=='dʐː':
   v=list(pp);v[-1]='tʂ';out.append(v)
 return out

def explicit_sibilant_assimilation_variants(pp):
 # Explicit Russian regressive assimilation/abrasion rules observed in natural
 # continuous speech: dental sibilant + hushing sibilant often surfaces as one
 # hushing consonant rather than a fully separated MFA cluster. This is not a
 # free deletion rule; it applies only to the narrow sibilant context below.
 out=[]
 for i in range(len(pp)-1):
  a=str(pp[i]);b=str(pp[i+1])
  if a in ('s̪','z̪') and b in ('ʂ','ʂː','tʂ','tʂː','dʐ','dʐː'):
   v=list(pp[:i])+[b]+list(pp[i+2:])
   if v not in out:out.append(v)
 return out

def main():
 lm=dict(np.load(os.environ.get('TRIELM','/tmp/ruwiki-sparse-lm-fixed-top20000-alpha3.npz')));vocab=list(map(str,lm['vocab']))
 if os.environ.get('ORACLEVOCAB','0')!='0':vocab=[]
 elif os.environ.get('VOCABTOP','0')!='0':vocab=vocab[:int(os.environ.get('VOCABTOP','1000'))]
 import json
 extra=[w for w in os.environ.get('EXTRAWORDS','').split(',') if w]
 if os.environ.get('MSWEXTRA','1')!='0':
  try:extra+=list(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
  except Exception:pass
 for w in extra:
  if w not in vocab:vocab.append(w)
 # Extra lexical entries are valid backoff words even when absent from the
 # frequency-truncated sparse LM. Extend the finite-state LM arrays with a
 # deterministic high-cost backoff row instead of leaving terminal IDs outside
 # the transition matrices (which made rare oracle words physically absent or
 # invalid in the beam).
 norig=len(lm['unigram'])
 if len(vocab)>norig:
  pad=len(vocab)-norig;lm=dict(lm)
  lm['unigram']=np.concatenate([lm['unigram'],np.full(pad,16.0,dtype=lm['unigram'].dtype)])
  lm['rowconst']=np.concatenate([lm['rowconst'],np.full(pad,16.0,dtype=lm['rowconst'].dtype)])
  lm['up']=np.concatenate([lm['up'],np.full(pad,float(np.exp(-16.0)),dtype=lm['up'].dtype)])
 import explicit_russian_g2p as rg2p
 entries={}
 for w in vocab:
  base=None
  if w in pb.g['entries']:base=pb.g['entries'][w]
  elif w in pb.g.get('allentries',{}):base=pb.g['allentries'][w]
  else:
   vv=rg2p.variants(w)
   if vv:base=vv[0]
  if base is not None:
   variants=[list(base)]
   if os.environ.get('G2PVAR','0')!='0':
    for vv in rg2p.variants(w):
     vv=list(vv)
     if vv and vv not in variants:variants.append(vv)
   if os.environ.get('AFFVAR','1')!='0':
    vv2=[]
    for pp in variants:
     for qq in explicit_final_affricate_variants(pp):
      if qq not in vv2:vv2.append(qq)
    variants=vv2
   if os.environ.get('ASSIMVAR','0')!='0':
    vv2=[]
    for pp in variants:
     for qq in [list(pp)]+explicit_sibilant_assimilation_variants(pp):
      if qq not in vv2:vv2.append(qq)
    variants=vv2
   entries[w]=variants if len(variants)>1 else variants[0]
 if os.environ.get('UNIT','phone')=='piece':
  import importlib.util
  spec=importlib.util.spec_from_file_location('tok','/home/ubuntu/repos/Tiny/research/rules-blood/scripts/validate_tokenizer_roundtrip.py');tm=importlib.util.module_from_spec(spec);spec.loader.exec_module(tm)
  inv,allpieces=tm.load();allowed=tm.russian_allowed(allpieces,inv['settings'])
  pentries={};missing=[]
  blankmode=os.environ.get('BLANKMODE','none')
  for w in vocab:
   forms=[]
   for surface in (w,w[:1].upper()+w[1:]):
    ids=tm.encode_word(allpieces,allowed,surface)
    if ids:
     pp=[allpieces[i].casefold() for i in ids]
     variants=[pp]
     if blankmode=='optional' and len(pp)>1:
      npos=len(pp)-1;variants=[]
      for mask in range(1<<min(npos,4)):
       qq=[]
       for i,pz in enumerate(pp):
        if i and (mask>>(i-1))&1:qq.append('<filler_high>')
        qq.append(pz)
       variants.append(qq)
     for v in variants:
      if v not in forms:forms.append(v)
   if forms:pentries[w]=forms if len(forms)>1 else forms[0]
   else:missing.append(w)
  entries=pentries
  print('piece entries',len(pentries),'missing',len(missing),missing[:8])
 lex=build_canonical_trie(vocab,entries,per=int(os.environ.get('PER','2')))
 print('lex states',lex['nstates'],'nodes',lex['nnodes'],'terminals',len(lex['termwid']))
 wstats=pickle.load(open('/tmp/fleurs-word-durations-continuous.pkl','rb'))['words'];phstats=pickle.load(open(os.environ.get('DURSTATS','/tmp/fleurs-phone-duration-stats-blanksplit22.pkl'),'rb'))['phones'];phstats.setdefault('<filler_high>',{'mean':13.7,'std':4.0,'q10':8.0,'q50':16.0,'q90':16.0,'n':301})
 dm=[];ds=[];dmin=[];dmax=[]
 for w in vocab:
  x=wstats.get(w)
  if x and x.get('n',0)>=3:mu=float(x['mean']);sd=max(8.0,float(x.get('std',0.0)),mu*0.25);lo=max(4,float(x.get('q10',x['mean']))-12);hi=float(x.get('q90',x['mean']))+24
  else:
   ph=entries.get(w,[])
   if ph and isinstance(ph[0],(list,tuple)):ph=ph[0]
   pest=sum(phstats.get(str(p).casefold(),{'mean':8.0})['mean'] for p in ph);mu=max(10.0,10.69659492-2.08842865*len(ph)+0.98702155*pest);sd=max(12.0,mu*0.3);lo=max(4,mu*.5);hi=mu*1.6+20
  dm.append(mu);ds.append(sd);dmin.append(lo);dmax.append(hi)
 dm=np.array(dm,dtype=np.float32);ds=np.array(ds,dtype=np.float32);dmin=np.array(dmin,dtype=np.float32);dmax=np.array(dmax,dtype=np.float32)
 if os.environ.get('HARDDUR','1')=='0':dmin[:]=0;dmax[:]=10000
 sp=int(os.environ.get('SEL','0'));row=row_duration_scan_lib.build_row(sp,['что']);Z=row['Z']
 zstart=int(os.environ.get('ZSTART','0'));zend=int(os.environ.get('ZEND','0'));zend=zend or len(Z)
 if zstart or zend<len(Z):Z=Z[zstart:zend].copy()
 pm=pickle.load(open(os.environ.get('POST','/tmp/cont-phone-posterior-pca32.pkl'),'rb'))
 phase=os.environ.get('PHASEPOST','0')!='0'
 emi,emap,free,P,ww=posterior_trie_inputs(Z,lex,pm,float(os.environ.get('PRIOR','1.5')),phase)
 if os.environ.get('HYBRIDFILL','0')!='0':fc=np.minimum(free,row['ff']).astype(np.float32)
 else:fc=free
 if os.environ.get('BLANKPOST',''):
  fc=blank_posterior_costs(Z,pickle.load(open(os.environ.get('BLANKPOST'),'rb')))
 if os.environ.get('POSTFILLER','0')!='0' and '<filler>' in list(pm['names']):
  namesnow=list(pm['names']);fcols=[namesnow.index(x) for x in ('<filler>','<filler_high>') if x in namesnow]
  lp=P[:,fcols[0]].astype(np.float32)
  for fcix in fcols[1:]:lp=np.logaddexp(lp,P[:,fcix].astype(np.float32))
  fc=(-lp).astype(np.float32)
 if os.environ.get('FLOOP','0')!='0':
  loopnames=list(pm['names'])
  if os.environ.get('EXACTMARG','1')!='0' and any('|' in str(n) for n in loopnames):loopnames=center_marginal(np.zeros((1,len(loopnames)),dtype=np.float32),loopnames)[1]
  fc,loopcum=constrained_free_loop(P,loopnames,float(os.environ.get('PRIOR','1.5')),ww,per=int(os.environ.get('PER','2')),pdurscale=float(os.environ.get('PDUR','0.25')),coef=float(os.environ.get('PHCOEF','0.5')),trscale=float(os.environ.get('FTR','0')))
 if os.environ.get('SILGATE',''):
  bc=blank_posterior_costs(Z,pickle.load(open(os.environ.get('SILPOST','/tmp/blank-lowenergy-posterior-pca32.pkl'),'rb')))
  ee=Z[:,43].astype(np.float32);thr=float(os.environ.get('SILGATE','-0.2'))
  fc=np.where(ee<thr,np.minimum(fc,bc),fc).astype(np.float32)
 if os.environ.get('FHUGE','0')!='0':fc=(fc+1000.0).astype(np.float32)
 maxr=48;phcost=np.zeros((lex['nstates'],maxr+1),dtype=np.float32)
 for si,p in enumerate(lex['center']):
  if os.environ.get('ROBUSTPH','1')!='0':cc=robust_duration_cost_matrix([p],phstats,maxr,float(os.environ.get('PHCOEF','0.5')),os.environ.get('DQLO','q10'),os.environ.get('DQHI','q90'))[0]
  else:
   cc=duration_cost_matrix([p],pb.g['durstats'],maxr,0.5)[0];cc=cc-cc[1:].min()
  phcost[si]=cc
 t0=time.time();events=[];final=None;margin2=np.full_like(margin,-np.inf) if 'margin' in locals() else None;start2=np.full_like(start,-1) if 'start' in locals() else None
 if os.environ.get('DECODER','contrast') in ('single','singleocc'):
  dec=decode_trie_phoneocc_fc if os.environ.get('DECODER','contrast')=='singleocc' else decode_trie_fc
  kw={}
  if dec is decode_trie_phoneocc_fc:kw=dict(phcost=phcost,pdurscale=float(os.environ.get('PDUR','0.5')),statecap=int(os.environ.get('SCAP','48')))
  fh,endnow,margin,start,bp,fwill,startsrc,events,final=dec(emi,fc,lex,lm,wip=float(os.environ.get('WIP','5')),fp=float(os.environ.get('FP','0')),enter=float(os.environ.get('ENTER','0')),exitp=float(os.environ.get('EXITP','0')),lmscale=float(os.environ.get('LMS','0')),emap=emap,occpen=float(os.environ.get('OCC','0')),durmean=dm,durstd=ds,durpen=float(os.environ.get('DPEN','0')),durmin=dmin,durmax=dmax,**kw)
  # Original single-start decoder returns local acoustic cost (lower is better).
  # Convert it to the same filler-contrastive margin convention as the multistart
  # diagnostic so downstream arc extraction can consume both artifact types.
  pref=np.r_[0.0,np.cumsum(fc).astype(np.float32)]
  localcost=margin.copy();margin=np.full_like(localcost,-np.inf)
  ii,jj=np.nonzero(np.isfinite(localcost))
  for t,w in zip(ii,jj):
   st=int(start[t,w])
   if st>=0:margin[t,w]=(pref[t+1]-pref[st])-localcost[t,w]-float(os.environ.get('WIP','5'))
  print('events',[(vocab[w],a,b) for w,a,b in events],'final',final)
 else:
  fh,endnow,margin,start,margin2,start2,minend,minendwid,predwid,predend,endstart,events,final=decode_trie_multistart_contrast_phoneocc_fc(emi,fc,lex,lm,wip=float(os.environ.get('WIP','5')),fp=float(os.environ.get('FP','0')),enter=float(os.environ.get('ENTER','0')),exitp=float(os.environ.get('EXITP','0')),lmscale=float(os.environ.get('LMS','0')),emap=emap,occpen=float(os.environ.get('OCC','0')),durmean=dm,durstd=ds,durpen=float(os.environ.get('DPEN','0')),durmin=dmin,durmax=dmax,K=int(os.environ.get('K','2')),statecap=int(os.environ.get('SCAP','24')),phcost=phcost,pdurscale=float(os.environ.get('PDUR','0.25')),beamwidth=float(os.environ.get('BEAMW','0')),depthbeam=int(os.environ.get('DEPTHBEAM','0')))
 if margin2 is None:margin2=np.full_like(margin,-np.inf);start2=np.full_like(start,-1)
 print('events',[(vocab[w],a,b) for w,a,b in events],'final',final)
 print('decode',time.time()-t0)
 tag=os.environ.get('TAG','')+'-ct'
 out=f"/tmp/canonpost-{sp}-k{os.environ.get('K','2')}-prior{os.environ.get('PRIOR','1.5')}-wip{os.environ.get('WIP','5')}-pdur{os.environ.get('PDUR','0.25')}-hy{os.environ.get('HYBRIDFILL','0')}-hd{os.environ.get('HARDDUR','1')}-rb{os.environ.get('ROBUSTPH','1')}{tag}.pkl"
 obj={'sp':sp,'row':row['st']['row'],'vocab':vocab,'marginnow':margin,'startnow':start,'margin2now':margin2,'start2now':start2,'fc':fc,'fhist':fh,'config':dict(os.environ),'lexmeta':{'nstates':lex['nstates'],'nnodes':lex['nnodes']},'events':events,'final':final}
 if os.environ.get('COMPACTTARGETS','0')!='0':
  import json
  tw=sorted(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
  keep=sorted(set([w for w in tw if w in vocab]+[vocab[wid] for wid,a,b in events if 0<=wid<len(vocab)]+[w for w in os.environ.get('EXTRAWORDS','').split(',') if w in vocab and w]))
  ids=np.array([vocab.index(w) for w in keep],dtype=np.int64);tws=keep
  obj['marginnow']=margin[:,ids].copy();obj['startnow']=start[:,ids].copy();obj['margin2now']=margin2[:,ids].copy();obj['start2now']=start2[:,ids].copy();obj['endnowcompact']=endnow[:,ids].copy();obj['vocab']=tws;obj['compacttargets']=True
 if os.environ.get('SAVEEND','0')!='0':obj['endnow']=endnow
 pickle.dump(obj,open(out,'wb'))
 print('saved',out)
if __name__=='__main__':main()
