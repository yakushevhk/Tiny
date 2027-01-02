# Lattice-candidate verification with explicit left-context filler plus duration occupancy.
# Duration penalties use phone occupancy distributions backtraced from acoustic Viterbi alignment.
# Research prototype: beam lattice generates recall candidates; strict explicit filler
# supplies an absolute acoustic rejection score for each candidate.
import os,sys,json,pickle,glob,numpy as np,time,collections
os.environ.setdefault('TRIMREL','1e-9')
exec(open('/tmp/probe_fast_verifier_notrim_batch.py').read().split('cases=')[0])
# Controlled antiword-coverage variant: exact + one-sided continuous-context backoff.
model=pickle.load(open(os.environ.get('SCANMODEL','/tmp/triphone-gaussian-blanksplit22-combined16-adapttrain.pkl'),'rb'))
var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1
a=(model['mu'].astype(np.float32),(1/var).astype(np.float32),np.log(var).astype(np.float32),model['weights'].astype(np.float32),pmf['mu'].astype(np.float32),(1/np.maximum(pmf['var'],1e-5)).astype(np.float32),np.log(np.maximum(pmf['var'],1e-5)).astype(np.float32),pmf['weights'].astype(np.float32))
from fast_cascade_lib import prepare,prep_filler,extract_events,build_lexicon
from scanword_lookup_lib import scanword_lookup_trace,flattened_state_costs
from scanword_duration_lib import scanword_lookup_trace_dur,scanword_lookup_trace_dur_cost
from context_phone_filler_lib import compile_context_loop,context_loop_fast,context_cost_matrix,context_loop_fast_cost
if '/tmp' not in sys.path:sys.path.insert(0,'/tmp')
from scanword_duration_explicit_lib import scanword_lookup_duration_explicit,duration_cost_matrix,robust_duration_cost_matrix

def prepare_candidates(pk,rid,candwords):
 r=pk['rows'][rid];Z,ta=pk['feat_ta'](r)
 cand=sorted(set(w for w in candwords if w in pk['entries']))
 lex=build_lexicon(cand,pk['entries'],model,pmf,per=2)
 cost=flattened_state_costs(Z,lex['cls'].astype(np.int64),lex['typ'].astype(np.int64),*a,20.0)*ascale
 return {'row':r,'Z':Z,'cand':cand,'lex':lex,'cost':cost,'pk':pk}

def vocab_targetctx_phone():
 pmf2=pickle.load(open('/tmp/fleurs-phone-backoff-blanksplit22-mix16.pkl','rb'))
 if os.environ.get('FULLVOCAB','0')=='1':
  lm=dict(np.load(os.environ.get('SCANLM','/tmp/ruwiki-sparse-lm-top20000-alpha3.npz')));vocab=list(map(str,lm['vocab']))
 else:
  lm=dict(np.load('/tmp/ruwiki-sparse-lm-top10000-alpha3.npz'));oldv=list(map(str,lm['vocab']));cx=set(pickle.load(open('/tmp/target-context-v1.pkl','rb'))['context'])
  keep=[i for i,w in enumerate(oldv) if w in cx];vocab=[oldv[i] for i in keep]
 return vocab+['<ph_'+ph+'>' for ph in pmf2['phones']]


durstats=pickle.load(open(os.environ.get('DURSTATS','/tmp/fleurs-phone-durations-acoustic-aligned-r2.pkl'),'rb'))['phones']

_iwf=None
def interword_filler_cost(Z):
 global _iwf
 if _iwf is None:
  fn=os.environ.get('IWMODEL','/tmp/fleurs-interword-blank-transition-filler-kmeans16.pkl')
  q=pickle.load(open(fn,'rb'));vv=np.maximum(q['variances'],1e-5)
  _iwf=(q['means'].astype(np.float32),(1/vv).astype(np.float32),np.log(vv).astype(np.float32),q['log_weights'].astype(np.float32))
 mu,iv,ln,lw=_iwf
 d=Z[:,None,:].astype(np.float32)-mu[None,:,:]
 ll=lw[None,:]-0.5*(ln.sum(axis=1)[None,:]+np.sum(d*d*iv[None,:,:],axis=2))
 return (-np.max(ll,axis=1)).astype(np.float32)

def duration_metrics(durs,phones):
 ds=np.array(durs,dtype=np.float32);means=np.array([durstats.get(p,{'mean':7.0})['mean'] for p in phones],dtype=np.float32)
 props=means/max(means.sum(),1e-6);obs=ds/max(ds.sum(),1e-6)
 chi=float(((obs-props)**2/(props+0.03)).sum()) if len(ds)==len(phones) else 999.0
 pred=means.sum();rate=float(ds.sum()/max(pred,1e-6));abspen=0.0;zsum=0.0
 if len(ds)==len(phones):
  for d,p,m in zip(ds,phones,means):
   st=durstats.get(p,{'std':5.0,'q90':14.0,'q10':2.0});sc=max(0.5,rate);q90=st['q90']*sc;q10=st['q10']*sc
   abspen+=max(0.0,float(d)-q90)**2/max(q90,1.0)+max(0.0,q10-float(d))**2/max(q10,1.0)
   zsum+=((float(d)-m*sc)/(st['std']*sc+2.0))**2
 else:abspen=zsum=999.0
 return chi,float(abspen),float(zsum),rate

def overlap(a,b,c,d):return max(0,min(b,d)-max(a,c))/max(1,min(b-a,d-c))

def extract_events_broad(x,vocab,targets,K=6,minframe=5):
 # Broad lattice recall: any lexical word reaching the local top-K at a frame is a
 # candidate, provided that word is locally optimal in a +/-3 frame neighborhood.
 # This keeps correct broad competitors instead of restricting verification to the
 # 100 command targets.
 E=x['endnow'];T=len(E);lexinds=np.array([i for i,w in enumerate(vocab) if not w.startswith('<ph_')],dtype=np.int64)
 LX=E[:,lexinds];order=np.argsort(LX,axis=1);ev=[]
 for t in range(minframe,T):
  loc0=max(0,t-3);loc1=min(T,t+4)
  for brank,li in enumerate(order[t,:K]):
   wi=int(lexinds[li]);vv=E[:,wi]
   # Retain competitive top-K word ends even when terminal self-loops keep
   # decreasing the cumulative endnow cost. Scanning, not endnow curvature,
   # estimates the acoustic boundary; the old local-minimum rule missed correct
   # broad context words such as `сезоне` (rank 4 at the true end).
   if np.isfinite(vv[t]) and vv[t]<1e20:
    ev.append((t,vocab[wi],int(brank),float(vv[t])))
 # always retain final backtraced output events: terminal-state self-loops mean
 # endnow local minima often miss correct words even when the global path uses them.
 for wi,a,b in x.get('events',[]):
  if 0<=b<len(E) and not vocab[wi].startswith('<ph_'):
   ev.append((int(b),vocab[wi],0,float(E[b,wi])))
 # always retain command-target events even when they are outside broad top-K
 ev.extend(extract_events(x,vocab,targets,K=int(os.environ.get('TARGETK','30')),minframe=minframe))
 # Cluster duplicate word-end evidence independently per word. Sorting purely by
 # frame interleaves words and therefore fails to collapse repeated top-K ends.
 byword={}
 for z in ev:byword.setdefault(z[1],[]).append(z)
 out=[]
 for w,zz in byword.items():
  zz.sort()
  cur=[]
  for z in zz:
   if cur and z[0]-cur[-1][0]<=8:cur.append(z)
   else:
    if cur:out.append(min(cur,key=lambda q:(q[2],q[3])))
    cur=[z]
  if cur:out.append(min(cur,key=lambda q:(q[2],q[3])))
 out.sort()
 return out


# Compact corpus-attested morphological closure used as a controlled antiword
# augmentation. Generation is deterministic suffix replacement plus explicit G2P;
# no learned model or neural component.
import difflib as _difflib
try:
 from explicit_russian_g2p import variants as _g2p_variants
except Exception:_g2p_variants=None
_rawuni=pickle.load(open('/tmp/ruwiki-uni-fixed.pkl','rb')) if os.path.exists('/tmp/ruwiki-uni-fixed.pkl') else {}
_MEND=set('а е и о у ы я ь й л т н в ж з с р м'.split())
_MEND.update('ам ем им ом ум ям ах ех их ох ух ях ой ей ий ый ая яя ое ее уе ые ие ого его ому ему ух ых им ым юю ии ла ло ли ть ет ит ут ют ат ят ал ел ил ала ело ило али ели или ать ить еть ает еет иет ают еют иют ется ится лся лась лось лись ен ена ено ены ан ана ано ны на но та то ты'.split())
_MEND=sorted(_MEND,key=lambda x:(len(x),x))
def morph_gen(w,cap=4):
 if len(w)<4 or w.startswith('<ph_'):return []
 outs=[];seen=set()
 for strip in (1,2,3):
  if len(w)<=strip+2:continue
  stem=w[:-strip]
  for e in _MEND:
   q=stem+e
   if q==w or q in seen or len(q)<3 or _rawuni.get(q,0)<2:continue
   ratio=_difflib.SequenceMatcher(None,w,q).ratio()
   if ratio<float(os.environ.get('MORPHRATIO','0.6')):continue
   seen.add(q);outs.append((q,_rawuni[q],ratio))
 outs.sort(key=lambda z:(z[2]*(z[1]**0.25),z[1]),reverse=True)
 # Rare passive/participle forms are grammatically critical antiwords but lose a
 # purely frequency-weighted cap (for example correct `сообщено` versus frequent
 # wrong `сообщил/сообщила`). Retain them explicitly when corpus-attested.
 crit=[z for z in outs if z[0].endswith(('ено','ена','ены','ен'))]
 merged=[];seen2=set()
 for z in outs[:cap]+crit:
  if z[0] not in seen2:merged.append(z);seen2.add(z[0])
 return merged

cm=pickle.load(open(os.environ.get('CTXMODEL','/tmp/triphone-gaussian-blanksplit22-one-sided16-adapttrain.pkl'),'rb'))
pbx=np.load('/tmp/ruwiki-mfa-phone-bigram.npz');pindx={str(p):i for i,p in enumerate(pbx['phones'])}
ctxcomp=compile_context_loop(cm,(pindx,pbx['costs'].astype(np.float32)),per=2)
vocab=vocab_targetctx_phone();targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
# Keep only active-vocabulary pronunciations; the full MFA dict is ~416k words
# and dominates verifier RSS even though only a small lattice vocabulary is used.
allentries=entries
entries={w:entries[w] for w in vocab if w in entries}
oracle_by_row={}
if os.environ.get('ORACLEWORDS','0')=='1':
 # Upper-bound diagnostic only: expose transcript words to the scanner to test
 # whether compositional decoding would work with perfect lexicon coverage.
 # This is never runtime evidence or a recognition input.
 import re as _re
 for line in open('/tmp/fleurs-continuous-validation.jsonl',encoding='utf-8'):
  z=json.loads(line);ii=int(z.get('idx',z.get('index',len(oracle_by_row))))
  ws=set(_re.findall(r'[а-яё]+',z['ref'].casefold()))
  oracle_by_row[ii]=ws
  for w in ws:
   if w in allentries:entries[w]=allentries[w]
if os.environ.get('REDUCE_FINAL_E','0')=='1':
 # Explicit continuous-speech vowel-reduction control. Word-final MFA /e/ is
 # frequently realized closer to [ɪ]; this is a pronunciation-variant rule,
 # not weight retraining. Scanner-only ablation before any runtime adoption.
 entries={w:(ph[:-1]+['ɪ'] if ph and str(ph[-1]).casefold()=='e' else ph) for w,ph in entries.items()}
 pk=dict(pk);pk['entries']=entries
ascale=float(os.environ.get('VASCALE','0.1'))
pp=float(os.environ.get('VPP','20'));restart=float(os.environ.get('VRESTART','1000000'));mid=float(os.environ.get('VMID','1000000'))
sel=os.environ.get('SELIDX')
indices=[int(sel)] if sel is not None else (list(range(88)) if os.environ.get('ALL88','0')=='1' else list(range(8))+list(range(78,86)))
allout=[]
beamvi={w:i for i,w in enumerate(vocab)}
for ii in indices:
 fs=glob.glob(f"/tmp/beam-config-{os.environ.get('BEAMTAG','nbp20all')}{ii}-*.pkl")
 if not fs:continue
 x=pickle.load(open(fs[0],'rb'));rid=x['row'];t0=time.time()
 ev=extract_events_broad(x,vocab,targets,K=int(os.environ.get('BROADK','6')),minframe=5)
 if os.environ.get('ALLTARGETS','1')=='1':
  have=set(z[1] for z in ev)
  for tw in sorted(targets):
   if tw in entries and tw not in have:ev.append((0,tw,999,0.0))
 if os.environ.get('ORACLEWORDS','0')=='1':
  have=set(z[1] for z in ev)
  for bw in sorted(oracle_by_row.get(ii,set())):
   if bw in entries and bw not in have:ev.append((0,bw,999,0.0))
 if os.environ.get('TOPFREQ'):
  # Frequency-ranked compact background lexicon. Keep the original LM order for
  # beam-column indexing, but scan only frequent non-target words.
  nf=int(os.environ['TOPFREQ']);lm2=dict(np.load(os.environ.get('SCANLM','/tmp/ruwiki-sparse-lm-top20000-alpha3.npz')));lmv=list(map(str,lm2['vocab']));freqorder=np.argsort(np.asarray(lm2['unigram']));freqset=set(lmv[int(q)] for q in freqorder[:nf])
  # Do not filter out beam-suggested low-frequency words: they are acoustically
  # indicated antiwords and morphological seeds. TOPFREQ only supplements them
  # with frequent compositional background words.
  have=set(z[1] for z in ev)
  for bw in sorted(freqset):
   if bw in entries and bw not in have:ev.append((0,bw,999,0.0))
 if os.environ.get('MORPHAUG','0')=='1':
  # Generate only around strongest recall-beam seeds, not around every frequency
  # background word; otherwise the closure becomes a disguised full dictionary.
  seedev=sorted([z for z in ev if (not z[1].startswith('<ph_')) and z[1] not in targets and z[2]<900],key=lambda z:(z[2],z[3]))[:int(os.environ.get('MORPHSEEDS','80'))]
  have=set(z[1] for z in ev);added=0
  for t,sw,rank0,endcost0 in seedev:
   for q,fr,ratio in morph_gen(sw,int(os.environ.get('MORPHCAP','4'))):
    if q in have:continue
    if q not in entries:
     if q in allentries:entries[q]=allentries[q]
     elif _g2p_variants:
      vv=_g2p_variants(q)
      if vv:entries[q]=vv[-1]
    if q in entries:
     ev.append((t,q,999,endcost0));have.add(q);added+=1
  print('MORPHAUG seeds',len(seedev),'added',added,flush=True)
 print('EVENTS',len(ev),flush=True)
 # Backtraced pseudo-phone occupancy is valuable compositional evidence: the
 # recall beam often absorbs short function words as `<ph_v>`/`<ph_k>` exactly
 # where they occur. Use those intervals as additional localized scan seeds;
 # endpoint-independent full-span peeling otherwise ranks the correct weak
 # occurrence below unrelated consonants.
 pseudo_events=[]
 for wi,pa,pb in x.get('events',[]):
  if wi<len(vocab) and str(vocab[wi]).startswith('<ph_'):
   pseudo_events.append((str(vocab[wi])[4:-1],int(pa),int(pb)))
 st=prepare_candidates({**pk,'entries':entries},rid,sorted(set(w for t,w,rank,cost in ev)))  # absolute score needs only lattice candidates; pass morph/G2P-augmented entries
 ctxcost=context_cost_matrix(st['Z'],ctxcomp)
 cache={};rows=[]
 ids_by={w:np.where(st['lex']['wid']==cj)[0].astype(np.int64) for cj,w in enumerate(st['cand'])}
 evby=collections.defaultdict(list)
 for ee in ev:evby[ee[1]].append(ee)
 seenfull=set()
 for t,w,rank,endcost in ev:
  if w not in ids_by or not len(ids_by[w]):continue
  fullspan=os.environ.get("FULLSPAN","0")=="1"
  if fullspan:
   if w in seenfull:continue
   seenfull.add(w)
  nph=len(entries[w]);durs=sorted(set([max(12,int(float(os.environ.get("SCANMINDPH","6"))*nph)),max(16,int(float(os.environ.get("SCANMIDDPH","8"))*nph)),max(20,int(float(os.environ.get("SCANMAXDPH","10"))*nph))]));scans=[]
  if fullspan:durs=[max(20,len(st["Z"]))]
  for dur in durs:
   for off in ((-5,0,5) if not fullspan else (0,)):
    bb=int(round(t+off));aa=bb-dur;lo=max(0,aa-15);hi=min(len(st['Z']),bb+16)
    if fullspan:lo=0;hi=len(st['Z'])
    if hi-lo<8:continue
    key=(lo,hi)
    if key not in cache:
     zz=st['Z'][lo:hi];flow=prep_filler(pk['prepfill'](zz))*ascale
     inc=context_loop_fast_cost(ctxcost[lo:hi],ctxcomp,phonepen=pp,enter=0.0,costscale=ascale,restartpen=restart,midstartpen=mid)[1].astype(np.float32)
     iw=interword_filler_cost(zz)*ascale if os.environ.get('IWFILLER','0')=='1' else flow
     cache[key]=(np.minimum(np.minimum(flow,inc),iw).astype(np.float32),st['cost'][lo:hi])
    ff,cc=cache[key]
    phonepos=(st['lex']['depth'][ids_by[w]]//2).astype(np.int64)
    # Compact the per-word emission columns before scanning. Besides much better
    # cache locality, this makes iterative endpoint-independent peeling cheap:
    # after each best occurrence, suppress that interval and scan again for a
    # distinct lower-scoring occurrence of the same word.
    wcost0=np.ascontiguousarray(cc[:,ids_by[w]]).copy()
    wseq=np.arange(len(ids_by[w]),dtype=np.int64)
    npeel=(int(os.environ.get("NPEELS","3")) if w in targets else (int(os.environ.get("NPEELSHORT","1")) if len(entries[w])<=int(os.environ.get("SHORTPEELPHONES","6")) else 1)) if fullspan else 1
    wcost=wcost0.copy()
    for peel in range(npeel):
     if os.environ.get("DUREXPLICIT","0")=="1":
      dmkey=(w,len(entries[w]))
      if dmkey not in cache:
       dm=(robust_duration_cost_matrix(entries[w],durstats,int(os.environ.get("DURMAXR","32")),float(os.environ.get("DURROBUSTCOEF","0.5"))) if os.environ.get("DURROBUST","0")=="1" else duration_cost_matrix(entries[w],durstats,int(os.environ.get("DURMAXR","32"))))*float(os.environ.get("DURCOSTSCALE","1"));cache[dmkey]=(dm,float(dm[:,1:].min(axis=1).sum()))
      dm,dmin=cache[dmkey]
      ac,rs,re,odur,pcost,pfill=scanword_lookup_duration_explicit(wcost,wseq,phonepos,ff,dm)
      if os.environ.get("DURCENTER","1")=="1":ac+=dmin
     else:
      ac,rs,re,odur,pcost,pfill=scanword_lookup_trace_dur_cost(wcost,wseq,phonepos,ff,len(entries[w]))
     scans.append((float(ac),int(rs+lo),int(re+lo),lo,hi,dur,off,odur,pcost,pfill))
     if peel+1<npeel:
      ma=max(0,int(rs)-8);mb=min(len(wcost),int(re)+9)
      if mb>ma:wcost[ma:mb,:]=1e8
  if fullspan and len(entries[w])<=int(os.environ.get("PSEUDOSHORTPHONES","2")):
   for ph,pa,pb in pseudo_events:
    if ph not in entries[w]:continue
    pad0=int(os.environ.get("PSEUDOPAD0","12"));pad1=int(os.environ.get("PSEUDOPAD1","18"))
    lo2=max(0,pa-pad0);hi2=min(len(st['Z']),pb+pad1)
    if hi2-lo2<8:continue
    key2=(lo2,hi2)
    if key2 not in cache:
     zz=st['Z'][lo2:hi2];flow=prep_filler(pk['prepfill'](zz))*ascale
     inc=context_loop_fast_cost(ctxcost[lo2:hi2],ctxcomp,phonepen=pp,enter=0.0,costscale=ascale,restartpen=restart,midstartpen=mid)[1].astype(np.float32)
     iw=interword_filler_cost(zz)*ascale if os.environ.get('IWFILLER','0')=='1' else flow
     cache[key2]=(np.minimum(np.minimum(flow,inc),iw).astype(np.float32),st['cost'][lo2:hi2])
    ff2,cc2=cache[key2]
    ids2=ids_by[w]
    wcost2=np.ascontiguousarray(cc2[:,ids2]).copy()
    dmkey=(w,len(entries[w]))
    if dmkey in cache:dm,dmin=cache[dmkey]
    else:
     dm=(robust_duration_cost_matrix(entries[w],durstats,int(os.environ.get("DURMAXR","32")),float(os.environ.get("DURROBUSTCOEF","0.5"))) if os.environ.get("DURROBUST","0")=="1" else duration_cost_matrix(entries[w],durstats,int(os.environ.get("DURMAXR","32"))))*float(os.environ.get("DURCOSTSCALE","1"));cache[dmkey]=(dm,float(dm[:,1:].min(axis=1).sum()))
    ac2,rs2,re2,odur2,pcost2,pfill2=scanword_lookup_duration_explicit(wcost2,wseq,(st['lex']['depth'][ids2]//2).astype(np.int64),ff2,dm)
    if os.environ.get("DURCENTER","1")=="1":ac2+=dmin
    scans.append((float(ac2),int(rs2+lo2),int(re2+lo2),lo2,hi2,hi2-lo2,0,odur2,pcost2,pfill2))
  if not scans:continue
  # In full-span mode each scan entry is a distinct peeled occurrence, so emit
  # the top independent occurrences rather than only the global maximum. In the
  # legacy windowed mode entries are boundary variants of one scan and only the
  # best is a distinct candidate.
  if fullspan:
   # Short function words are compositionally critical but acoustically weak:
   # their correct occurrence is often only the 5th-15th best independent scan.
   # Emit peeled alternatives for them as well as for command targets; long
   # background words still emit only the best occurrence to control false
   # competition and lattice size.
   isshort=len(entries[w])<=int(os.environ.get("SHORTPEELPHONES","6"))
   nout=int(os.environ.get("NOUT","3")) if w in targets else int(os.environ.get("NOUTSHORT","10"))
   chosen=sorted(scans,key=lambda z:-z[0])[:nout] if (w in targets or isshort) else [max(scans,key=lambda z:z[0])]
  else:chosen=[max(scans,key=lambda z:z[0])]
  mean=float(np.mean([z[0] for z in scans]));pos=sum(z[0]>0 for z in scans)
  for best in chosen:
   tt,rank,endcost=t,rank,endcost
   if fullspan and evby.get(w):
    tt,_,rank,endcost=min(evby[w],key=lambda ee:abs(ee[0]-best[2]))
   chi,abspen,zsum,rate=duration_metrics(list(map(int,best[7])),entries[w])
   # Label by the scan-aligned interval rather than the lattice end alone: teacher
   # target intervals are TDT-quantized, while scan boundaries are acoustic estimates.
   good=any(w==rw and overlap(best[1],best[2],ra,rb)>=0.3 for rw,ra,rb in x['refs'])
   bv=beamvi.get(w)
   if bv is not None and tt<len(x['endnow']):
    _row=x['endnow'][int(tt)].copy();_bc=float(_row[bv]);_row[bv]=1e30;beamgap=float(_bc-np.min(_row))
   else:beamgap=0.0
   smean=best[0] if fullspan else mean
   rows.append({'ii':ii,'row':rid,'word':w,'end':int(tt),'rank':int(rank),'endcost':float(endcost),'beamgap':beamgap,'score':best[0],'mean':smean,'positive_windows':pos,'start':best[1],'finish':best[2],'good':bool(good),'durchi':chi,'durabs':abspen,'durz':zsum,'durrate':rate,'durations':list(map(int,best[7])),'phonecost':list(map(float,best[8])),'phonegain':list(map(float,np.asarray(best[9])-np.asarray(best[8]))),'scanlist':[(float(z[0]),int(z[5]),int(z[6]),int(z[1]),int(z[2])) for z in scans]})
 print('ROWOUT',ii,rid,'cand',len(rows),'prepare_scan_sec',round(time.time()-t0,2),flush=True)
 outpath=f"/tmp/lattice-{os.environ.get('OUTTAG','durverify')}-{ii}.pkl";pickle.dump(rows,open(outpath,'wb'))
 allout.extend(rows)
if sel is None:pickle.dump(allout,open(f"/tmp/lattice-{os.environ.get('OUTTAG','durverify')}-all.pkl",'wb'))
# compact summary
for lam in [0,20,50,100]:
 for th in [0,50,100]:
  adj=lambda z:z['score']-lam*z['durz']
  tp=sum(z['good'] and adj(z)>=th for z in allout);fp=sum((not z['good']) and adj(z)>=th for z in allout);fn=sum(z['good'] and adj(z)<th for z in allout);tn=sum((not z['good']) and adj(z)<th for z in allout)
  print('THLAM',lam,th,'tp fp fn tn',tp,fp,fn,tn,flush=True)
for z in sorted(allout,key=lambda q:(q['ii'],q['end'])):
 print('CAND',z['ii'],z['row'],z['word'],z['end'],'rank',z['rank'],'score',round(z['score'],2),'durz',round(z['durz'],2),'durchi',round(z['durchi'],2),'mean',round(z['mean'],2),'posw',z['positive_windows'],'iv',z['start'],z['finish'],'good',z['good'],flush=True)
