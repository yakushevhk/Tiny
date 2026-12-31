# Configurable continuous sparse-bigram beam diagnostic. Prints full word chains, not only target events.
import sys,json,numpy as np,pickle,os
sys.path.insert(0,'/tmp');sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
exec(open('/tmp/eval_sparse_beam_grid.py').read().split('lm=dict(')[0])
# The exec prefix defines robust feature/interval helpers. Rebuild all model-specific state explicitly.
from test_continuous_unigram_beam import build_lexicon,emissions_lexicon,filler_frames,filler_frames_lse,norm
from bigram_beam_lib import decode_sparse_bigram,make_boundary_costs
from build_fleurs_phone_rules import load_entries

def raw_flux(row,nframes):
 raw=frames_from_pcm(readwav(row['path']));tr,ta,tb=speech_segment_robust(raw)
 n=min(nframes,len(tr));flux=np.zeros(nframes,dtype=np.float32)
 if n>1:flux[1:n]=np.sqrt(((tr[1:n,:13]-tr[:n-1,:13])**2).sum(axis=1))
 return flux

def flux_startcost(row,nframes,spen):
 # Explicit acoustic word-onset prior: starts near a local spectral-flux peak are
 # cheap, starts inside steady phone acoustics are expensive. Flux is computed in
 # the same robust-trimmed cepstral frontend, before context concatenation.
 raw=frames_from_pcm(readwav(row['path']));tr,ta,tb=speech_segment_robust(raw)
 n=min(nframes,len(tr));flux=np.zeros(n,dtype=np.float32)
 if n>1:flux[1:]=np.sqrt(((tr[1:n,:13]-tr[:n-1,:13])**2).sum(axis=1))
 out=np.full(nframes,spen,dtype=np.float32)
 for t in range(nframes):
  a=max(0,t-4);b=min(n,t+5);mx=float(np.max(flux[a:b])) if b>a else 0.0
  strength=min(1.0,mx/40.0);out[t]=spen*(1.0-strength)
 return out

def load_model_pickle(modelpath,pmfpath):
 model=pickle.load(open(modelpath,'rb'));pmf=pickle.load(open(pmfpath,'rb'))
 var=np.maximum(model['var']*float(os.environ.get('VARSCALE','0.75'))-0.03,1e-5)+0.1
 arrays=(model['mu'].astype(np.float32),(1/var).astype(np.float32),np.log(var).astype(np.float32),model['weights'].astype(np.float32),pmf['mu'].astype(np.float32),(1/np.maximum(pmf['var'],1e-5)).astype(np.float32),np.log(np.maximum(pmf['var'],1e-5)).astype(np.float32),pmf['weights'].astype(np.float32))
 return model,pmf,arrays

def main():
 modelpath=os.environ.get('MODEL','/tmp/triphone-gaussian-blankaware22-16-adapttrain.pkl')
 pmfpath=os.environ.get('PMF','/tmp/fleurs-phone-backoff-blankaware22-mix16.pkl')
 fillerpath=os.environ.get('FILLER','/tmp/fleurs-compact-oov-low-filler-robust22-v2-k16.pkl')
 wip=float(os.environ.get('WIP','50'));fp=float(os.environ.get('FP','20'));lms=float(os.environ.get('LMS','2'));skip=float(os.environ.get('SKIP','10'));advpen=float(os.environ.get('ADVPEN','20'));framepen=float(os.environ.get('FRAMEPEN','0'))
 limit=int(os.environ.get('LIMIT','8'))
 lm=dict(np.load(os.environ.get('LM','/tmp/ruwiki-sparse-lm-alpha3.npz')));vocab=list(map(str,lm['vocab']));entries=load_entries();model,pmf,a=load_model_pickle(modelpath,pmfpath)
 if os.environ.get('TARGETCTX','0')=='1':
  # Compact command-context lexicon: targets plus strongest explicit Wiki bigram
  # predecessors/successors. This tests context-aware finite-state decoding without
  # the full 10k-vocabulary antiword beam.
  cx=set(pickle.load(open(os.environ.get('CTXART','/tmp/target-context-v1.pkl'),'rb'))['context'])
  oldv=list(map(str,lm['vocab']));keep=[i for i,w in enumerate(oldv) if w in cx];mp={old:i for i,old in enumerate(keep)}
  sel=np.array(keep,dtype=np.int32);mask=np.zeros(len(oldv),dtype=bool);mask[keep]=True
  em=mask[lm['edge_prev']]&mask[lm['edge_next']]
  lm['edge_prev']=np.array([mp[int(x)] for x in lm['edge_prev'][em]],dtype=np.int32);lm['edge_next']=np.array([mp[int(x)] for x in lm['edge_next'][em]],dtype=np.int32);lm['edge_cost']=lm['edge_cost'][em]
  lm['vocab']=np.array([oldv[i] for i in keep],dtype=str);lm['unigram']=lm['unigram'][sel];lm['rowconst']=lm['rowconst'][sel];lm['up']=lm['up'][sel]
  vocab=list(map(str,lm['vocab']))
 if os.environ.get('TARGETONLY','0')=='1':
  # Command-spotting control: restrict the global beam lexicon to the 100 target
  # commands. Broad vocabulary competition is then applied only by the explicit
  # local verifier, while the phone loop remains the compact unknown-speech path.
  tset0=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
  oldv=list(map(str,lm['vocab']));keep=[i for i,w in enumerate(oldv) if w in tset0];mp={old:i for i,old in enumerate(keep)}
  sel=np.array(keep,dtype=np.int32);mask=np.zeros(len(oldv),dtype=bool);mask[keep]=True
  em=mask[lm['edge_prev']]&mask[lm['edge_next']]
  lm['edge_prev']=np.array([mp[int(x)] for x in lm['edge_prev'][em]],dtype=np.int32);lm['edge_next']=np.array([mp[int(x)] for x in lm['edge_next'][em]],dtype=np.int32);lm['edge_cost']=lm['edge_cost'][em]
  lm['vocab']=np.array([oldv[i] for i in keep],dtype=str);lm['unigram']=lm['unigram'][sel];lm['rowconst']=lm['rowconst'][sel];lm['up']=lm['up'][sel]
  vocab=list(map(str,lm['vocab']))
 if os.environ.get('REDUCE_FINAL_E','0')=='1':
  # Explicit continuous-speech reduction control: word-final MFA /e/ is often
  # realized closer to [ɪ]. Oracle validation showed only improvements for this
  # limited substitution; it is not a learned weight or neural adaptation.
  entries={w:(ph[:-1]+['ɪ'] if ph and str(ph[-1]).casefold()=='e' else ph) for w,ph in entries.items()}
 if os.environ.get('REDUCE_FINAL_O','0')=='1':
  # Exploratory contrast: unstressed final /o/ is often [ɐ] in continuous
  # speech. Unlike final-e reduction, oracle evidence is mixed, so this remains
  # an explicit ablation rather than an accepted rule.
  entries={w:(ph[:-1]+['ɐ'] if ph and str(ph[-1]).casefold()=='o' else ph) for w,ph in entries.items()}
 # Optional constrained compositional unknown-speech loop: each pseudo-unit is
 # one explicit phone chain using context-marginalized backoff acoustics. Zero-cost
 # transitions connect phones arbitrarily, while a per-phone insertion cost controls
 # oversegmentation. This is a finite-state antiword/background path, not a neural model.
 phoneloop=os.environ.get('PHONELOOP','0')=='1';phonepen=float(os.environ.get('PHONEPEN','20'))
 if phoneloop:
  entries=dict(entries);baseV=len(vocab);pseudo=[]
  for ph in pmf['phones']:
   tok='<ph_'+ph+'>';entries[tok]=[ph];pseudo.append(tok)
  vocab=vocab+pseudo;V2=len(vocab);P=len(pseudo)
  lm={k:(v.copy() if hasattr(v,'copy') else v) for k,v in lm.items()}
  unkenter=float(os.environ.get('UNKENTER','0'))
  lm['vocab']=np.array(vocab,dtype=str);lm['unigram']=np.concatenate([lm['unigram'],np.full(P,unkenter,dtype=np.float32)])
  lm['rowconst']=np.concatenate([lm['rowconst'],np.zeros(P,dtype=np.float32)])
  lm['up']=np.concatenate([lm['up'],np.full(P,1e-12,dtype=np.float32)])
  ep=[];en=[];ec=[]
  # every real/pseudo predecessor can enter every pseudo phone; pseudo phones can
  # return to any lexical word or continue to any phone. Explicit insertion cost
  # is carried by per-word wip, so these finite edges themselves cost zero.
  phonectx=os.environ.get('PHONECTX','0')=='1'
  if phonectx:
   # Explicit phonotactic phone bigram costs estimated offline from licensed
   # Wikipedia unigram frequencies plus the open MFA pronunciation lexicon.
   phones=list(pmf['phones']);Vph=len(phones)
   pb=np.load('/tmp/ruwiki-mfa-phone-bigram.npz')
   pcost=pb['costs'];icost=pb['initial_costs']
   for pi,ph in enumerate(phones):
    srci=baseV+pi
    for pj in range(Vph):
     ep.append(srci);en.append(baseV+pj);ec.append(float(pcost[pi,pj]))
    # unknown -> known boundary is neutral in this compact control
    for ri in range(baseV):ep.append(srci);en.append(ri);ec.append(0.0)
   for ri in range(baseV):
    for pj in range(Vph):ep.append(ri);en.append(baseV+pj);ec.append(float(icost[pj])+unkenter)
  else:
   for pi in range(baseV,V2):
    ep.extend([pi]*V2);en.extend(range(V2));ec.extend([0.0]*V2)
   for ri in range(baseV):
    ep.extend([ri]*P);en.extend(range(baseV,V2));ec.extend([0.0]*P)
  lm['edge_prev']=np.concatenate([lm['edge_prev'],np.array(ep,dtype=np.int32)])
  lm['edge_next']=np.concatenate([lm['edge_next'],np.array(en,dtype=np.int32)])
  lm['edge_cost']=np.concatenate([lm['edge_cost'],np.array(ec,dtype=np.float32)])
  wiparr=np.full(V2,wip,dtype=np.float32);wiparr[baseV:]=phonepen
  pfp=float(os.environ.get("PFRAMEPEN","0"));framepenarr=np.full(V2,framepen,dtype=np.float32);framepenarr[baseV:]=pfp
 else:wiparr=np.full(len(vocab),wip,dtype=np.float32);framepenarr=framepen
 # Command words are the actual recognition task; broad antiwords exist only as
 # explicit competition/background. TWIP optionally lowers the target insertion
 # cost without changing acoustic or language-model evidence.
 targetset=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
 twip=os.environ.get('TWIP','')
 if twip:
  tv=float(twip)
  for wi,w in enumerate(vocab):
   if w in targetset:wiparr[wi]=tv
 lex=build_lexicon(vocab,entries,model,pmf,per=int(os.environ.get("PER","2")))
 fm=pickle.load(open(fillerpath,'rb'));fargs=(fm['means'].astype(np.float32),(1/np.maximum(fm['variances'].astype(np.float32),1e-5)).astype(np.float32),np.log(np.maximum(fm['variances'].astype(np.float32),1e-5)).astype(np.float32),fm['log_weights'].astype(np.float32))
 targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
 rows=[json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl') if json.loads(x)['split']=='validation'];tr={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
 print('config',modelpath,pmfpath,fillerpath,'param',wip,fp,lms,skip,advpen,framepen,'vocab',len(vocab),'states',lex['nstates'],flush=True)
 # select the same deterministic mix of first positive and target-free rows
 pos=[];neg=[]
 for rr in rows:
  rr_refs=[x for x in target_intervals(rr,tr[rr['id']],0) if x[0] in targets]
  if rr_refs and len(pos)<int(os.environ.get("NPOS","4")):pos.append(rr)
  elif not rr_refs and len(neg)<int(os.environ.get("NNEG","4")):neg.append(rr)
  if len(pos)>=int(os.environ.get("NPOS","4")) and len(neg)>=int(os.environ.get("NNEG","4")):break
 sel=(pos+neg)[:limit]
 if "SELIDX" in os.environ:sel=[sel[int(os.environ["SELIDX"])]]
 for r in sel:
  Z,ta=feat_ta(r);refs=[x for x in target_intervals(r,tr[r['id']],ta) if x[0] in targets]
  emi,emap=emissions_lexicon(Z,lex,*a);fc=(filler_frames_lse if os.environ.get("FILLERLSE","0")=="1" else filler_frames)(Z,*fargs);ascale=float(os.environ.get("ASCALE","1"));emi=emi*ascale;fc=fc*ascale;bep=float(os.environ.get("BEP","0"));
  # emi rows are type-aware compressed emissions. Invert emap to recover the
  # lexical/pseudo backoff type of each row; using raw class ids here would repeat
  # the exact/backoff collision bug.
  emityp=np.zeros(emi.shape[0],dtype=np.int32);emityp[emap]=lex["typ"]
  if bep:emi[emityp==1]+=bep*ascale
  pbep=float(os.environ.get("PBEP","0"))
  if pbep:emi[emityp==2]+=pbep*ascale
  durpen=float(os.environ.get('DURPEN','0'));durlow=float(os.environ.get('DURLOW','2.0'));durhigh=float(os.environ.get('DURHIGH','8.0'));pdurpen=float(os.environ.get('PDURPEN','0'))
  gdurpen=float(os.environ.get('GDURPEN','0'));durmean=durstd=None
  if gdurpen>0:
   durpen=max(durpen,gdurpen);durmin=np.zeros(len(vocab),dtype=np.float32);durmax=np.full(len(vocab),1e6,dtype=np.float32);durmean=np.zeros(len(vocab),dtype=np.float32);durstd=np.ones(len(vocab),dtype=np.float32)*1e6
   if phoneloop:
    dstats=pickle.load(open('/tmp/fleurs-phone-duration-stats-blanksplit22.pkl','rb'))['phones']
    for pi,ph in enumerate(pmf['phones']):
     st=dstats.get(ph)
     if st:durmean[baseV+pi]=st['mean'];durstd[baseV+pi]=st['std']+2.0
   # Optional lexical duration model: approximate word duration as the sum of
   # explicit phone-duration means/variances. This prevents one-phone antiwords
   # such as `с` from stretching across a whole unknown content word.
   if os.environ.get('LDUR','0')=='1':
    dstats=pickle.load(open('/tmp/fleurs-phone-duration-stats-blanksplit22.pkl','rb'))['phones'];gmean=float(np.mean([v['mean'] for v in dstats.values()]));gvar=float(np.mean([v['std']**2 for v in dstats.values()]))
    for wi,w in enumerate(vocab):
     if phoneloop and wi>=baseV:continue
     pp=[str(x).casefold() for x in entries.get(w,[])]
     if not pp:continue
     ms=[];vs=[]
     for ph in pp:
      st=dstats.get(ph);ms.append(st['mean'] if st else gmean);vs.append((st['std'] if st else gvar**0.5)**2)
     durmean[wi]=sum(ms);durstd[wi]=(sum(vs)**0.5)+3.0
  elif pdurpen>0:
   durpen=max(durpen,pdurpen);durmin=np.zeros(len(vocab),dtype=np.float32);durmax=np.full(len(vocab),1e6,dtype=np.float32)
   if phoneloop:
    dstats=pickle.load(open('/tmp/fleurs-phone-duration-stats-blanksplit22.pkl','rb'))['phones']
    for pi,ph in enumerate(pmf['phones']):
     st=dstats.get(ph)
     if st:durmin[baseV+pi]=st['q10'];durmax[baseV+pi]=st['q90']
  elif durpen>0:
   npharr=np.array([len(entries.get(w,[x])) for w,x in zip(vocab,[1]*len(vocab))],dtype=np.float32)
   durmin=npharr*durlow;durmax=npharr*durhigh
  else:durmin=durmax=None
  spen=float(os.environ.get('STARTPEN','0'));startcost=flux_startcost(r,len(Z),spen) if spen>0 else None
  ibpen=float(os.environ.get('IBPEN','0'));bcost=make_boundary_costs(raw_flux(r,len(Z)),ibpen) if ibpen>0 else None
  out=decode_sparse_bigram(Z,lex,emi,fc,lm,wip=wiparr,fp=fp,lmscale=lms,skip=skip,emap=emap,advpen=advpen,framepen=framepenarr,durmin=durmin,durmax=durmax,durpen=durpen,durmean=durmean,durstd=durstd,startcost=startcost,boundarycost=bcost)
  words=[vocab[w] for w,aa,bb in out['events']]
  tev=[]
  for w,aa,bb in out['events']:
   word=vocab[w]
   if word in targets:
    good=any(word==rw and overlap(aa,bb,ra,rb)>=0.3 for rw,ra,rb in refs);tev.append((word,aa,bb,good))
  print('ROW',r['id'],'refs',refs,'targets',tev,'words',' '.join(words),flush=True)
  pickle.dump({'row':r['id'],'events':out['events'],'margins':out['margins'],'refs':refs,'words':words,'endnow':out['endnow'],'final_source':out['final_source'],'decoder_score':out['score']},open(f'/tmp/beam-config-{os.environ.get("TAG","x")}-{r["id"]}.pkl','wb'))
if __name__=='__main__':main()
