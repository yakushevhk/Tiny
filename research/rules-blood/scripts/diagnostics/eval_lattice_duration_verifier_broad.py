# Lattice-candidate verification with explicit left-context filler plus duration occupancy.
# Duration penalties use phone occupancy distributions backtraced from acoustic Viterbi alignment.
# Research prototype: beam lattice generates recall candidates; strict explicit filler
# supplies an absolute acoustic rejection score for each candidate.
import os,sys,json,pickle,glob,numpy as np,time
os.environ.setdefault('TRIMREL','1e-9')
exec(open('/tmp/probe_fast_verifier_notrim_batch.py').read().split('cases=')[0])
# Controlled antiword-coverage variant: exact + one-sided continuous-context backoff.
model=pickle.load(open('/tmp/triphone-gaussian-blanksplit22-combined16-adapttrain.pkl','rb'))
var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1
a=(model['mu'].astype(np.float32),(1/var).astype(np.float32),np.log(var).astype(np.float32),model['weights'].astype(np.float32),pmf['mu'].astype(np.float32),(1/np.maximum(pmf['var'],1e-5)).astype(np.float32),np.log(np.maximum(pmf['var'],1e-5)).astype(np.float32),pmf['weights'].astype(np.float32))
from fast_cascade_lib import prepare,prep_filler,extract_events,build_lexicon
from scanword_lookup_lib import scanword_lookup_trace,flattened_state_costs
from scanword_duration_lib import scanword_lookup_trace_dur,scanword_lookup_trace_dur_cost
from context_phone_filler_lib import compile_context_loop,context_loop_fast,context_cost_matrix,context_loop_fast_cost
if '/tmp' not in sys.path:sys.path.insert(0,'/tmp')
from scanword_duration_explicit_lib import scanword_lookup_duration_explicit,duration_cost_matrix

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


durstats=pickle.load(open('/tmp/fleurs-phone-durations-acoustic-aligned-r2.pkl','rb'))['phones']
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

cm=pickle.load(open('/tmp/triphone-gaussian-blanksplit22-one-sided16-adapttrain.pkl','rb'))
pbx=np.load('/tmp/ruwiki-mfa-phone-bigram.npz');pindx={str(p):i for i,p in enumerate(pbx['phones'])}
ctxcomp=compile_context_loop(cm,(pindx,pbx['costs'].astype(np.float32)),per=2)
vocab=vocab_targetctx_phone();targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
# Keep only active-vocabulary pronunciations; the full MFA dict is ~416k words
# and dominates verifier RSS even though only a small lattice vocabulary is used.
entries={w:entries[w] for w in vocab if w in entries}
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
 st=prepare_candidates(pk,rid,sorted(set(w for t,w,rank,cost in ev)))  # absolute score needs only lattice candidates
 ctxcost=context_cost_matrix(st['Z'],ctxcomp)
 cache={};rows=[]
 ids_by={w:np.where(st['lex']['wid']==cj)[0].astype(np.int64) for cj,w in enumerate(st['cand'])}
 for t,w,rank,endcost in ev:
  if w not in ids_by or not len(ids_by[w]):continue
  nph=len(entries[w]);durs=sorted(set([max(12,int(float(os.environ.get("SCANMINDPH","6"))*nph)),max(16,int(float(os.environ.get("SCANMIDDPH","8"))*nph)),max(20,int(float(os.environ.get("SCANMAXDPH","10"))*nph))]));scans=[]
  for dur in durs:
   for off in (-5,0,5):
    bb=int(round(t+off));aa=bb-dur;lo=max(0,aa-15);hi=min(len(st['Z']),bb+16)
    if hi-lo<8:continue
    key=(lo,hi)
    if key not in cache:
     zz=st['Z'][lo:hi];flow=prep_filler(pk['prepfill'](zz))*ascale
     inc=context_loop_fast_cost(ctxcost[lo:hi],ctxcomp,phonepen=pp,enter=0.0,costscale=ascale,restartpen=restart,midstartpen=mid)[1].astype(np.float32)
     cache[key]=(np.minimum(flow,inc).astype(np.float32),st['cost'][lo:hi])
    ff,cc=cache[key]
    phonepos=(st['lex']['depth'][ids_by[w]]//2).astype(np.int64)
    if os.environ.get("DUREXPLICIT","0")=="1":
     dmkey=(w,len(entries[w]))
     if dmkey not in cache:
      dm=duration_cost_matrix(entries[w],durstats,32);cache[dmkey]=(dm,float(dm[:,1:].min(axis=1).sum()))
     dm,dmin=cache[dmkey]
     ac,rs,re,odur,pcost,pfill=scanword_lookup_duration_explicit(cc,ids_by[w],phonepos,ff,dm)
     if os.environ.get("DURCENTER","1")=="1":ac+=dmin
    else:
     ac,rs,re,odur,pcost,pfill=scanword_lookup_trace_dur_cost(cc,ids_by[w],phonepos,ff,len(entries[w]))
    scans.append((float(ac),int(rs+lo),int(re+lo),lo,hi,dur,off,odur,pcost,pfill))
  if not scans:continue
  best=max(scans,key=lambda z:z[0]);mean=float(np.mean([z[0] for z in scans]));pos=sum(z[0]>0 for z in scans)
  chi,abspen,zsum,rate=duration_metrics(list(map(int,best[7])),entries[w])
  # Label by the scan-aligned interval rather than the lattice end alone: teacher
  # target intervals are TDT-quantized, while scan boundaries are acoustic estimates.
  good=any(w==rw and overlap(best[1],best[2],ra,rb)>=0.3 for rw,ra,rb in x['refs'])
  bv=beamvi.get(w)
  if bv is not None and t<len(x['endnow']):
   _row=x['endnow'][int(t)].copy();_bc=float(_row[bv]);_row[bv]=1e30;beamgap=float(_bc-np.min(_row))
  else:beamgap=0.0
  rows.append({'ii':ii,'row':rid,'word':w,'end':int(t),'rank':int(rank),'endcost':float(endcost),'beamgap':beamgap,'score':best[0],'mean':mean,'positive_windows':pos,'start':best[1],'finish':best[2],'good':bool(good),'durchi':chi,'durabs':abspen,'durz':zsum,'durrate':rate,'durations':list(map(int,best[7])),'phonecost':list(map(float,best[8])),'phonegain':list(map(float,np.asarray(best[9])-np.asarray(best[8]))),'scanlist':[(float(z[0]),int(z[5]),int(z[6]),int(z[1]),int(z[2])) for z in scans]})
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
