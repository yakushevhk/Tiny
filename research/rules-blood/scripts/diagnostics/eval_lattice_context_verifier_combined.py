# Lattice-candidate verification with explicit left-context unknown-speech filler.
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
from context_phone_filler_lib import compile_context_loop,context_loop_fast,context_cost_matrix,context_loop_fast_cost

def prepare_candidates(pk,rid,candwords):
 r=pk['rows'][rid];Z,ta=pk['feat_ta'](r)
 cand=sorted(set(w for w in candwords if w in pk['entries']))
 lex=build_lexicon(cand,pk['entries'],model,pmf,per=2)
 cost=flattened_state_costs(Z,lex['cls'].astype(np.int64),lex['typ'].astype(np.int64),*a,20.0)
 return {'row':r,'Z':Z,'cand':cand,'lex':lex,'cost':cost,'pk':pk}

def vocab_targetctx_phone():
 lm=dict(np.load('/tmp/ruwiki-sparse-lm-top10000-alpha3.npz'));oldv=list(map(str,lm['vocab']));cx=set(pickle.load(open('/tmp/target-context-v1.pkl','rb'))['context'])
 keep=[i for i,w in enumerate(oldv) if w in cx];vocab=[oldv[i] for i in keep]
 pmf2=pickle.load(open('/tmp/fleurs-phone-backoff-blanksplit22-mix16.pkl','rb'))
 return vocab+['<ph_'+ph+'>' for ph in pmf2['phones']]

def overlap(a,b,c,d):return max(0,min(b,d)-max(a,c))/max(1,min(b-a,d-c))
cm=pickle.load(open('/tmp/triphone-gaussian-blanksplit22-one-sided16-adapttrain.pkl','rb'))
pbx=np.load('/tmp/ruwiki-mfa-phone-bigram.npz');pindx={str(p):i for i,p in enumerate(pbx['phones'])}
ctxcomp=compile_context_loop(cm,(pindx,pbx['costs'].astype(np.float32)),per=2)
vocab=vocab_targetctx_phone();targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
pp=float(os.environ.get('VPP','20'));restart=float(os.environ.get('VRESTART','1000000'));mid=float(os.environ.get('VMID','1000000'))
sel=os.environ.get('SELIDX')
indices=[int(sel)] if sel is not None else list(range(8))+list(range(78,86))
allout=[]
for ii in indices:
 fs=glob.glob(f'/tmp/beam-config-nbp20all{ii}-*.pkl')
 if not fs:continue
 x=pickle.load(open(fs[0],'rb'));rid=x['row'];t0=time.time()
 ev=extract_events(x,vocab,targets,K=int(os.environ.get('K','10')),minframe=5)
 st=prepare_candidates(pk,rid,sorted(set(w for t,w,rank,cost in ev)))  # absolute score needs only lattice candidates
 ctxcost=context_cost_matrix(st['Z'],ctxcomp)
 cache={};rows=[]
 ids_by={w:np.where(st['lex']['wid']==cj)[0].astype(np.int64) for cj,w in enumerate(st['cand'])}
 for t,w,rank,endcost in ev:
  if w not in ids_by or not len(ids_by[w]):continue
  nph=len(entries[w]);durs=sorted(set([max(10,4*nph),max(12,5*nph),max(14,6*nph)]));scans=[]
  for dur in durs:
   for off in (-5,0,5):
    bb=int(round(t+off));aa=bb-dur;lo=max(0,aa-15);hi=min(len(st['Z']),bb+16)
    if hi-lo<8:continue
    key=(lo,hi)
    if key not in cache:
     zz=st['Z'][lo:hi];flow=prep_filler(pk['prepfill'](zz))
     inc=context_loop_fast_cost(ctxcost[lo:hi],ctxcomp,phonepen=pp,enter=0.0,costscale=1.0,restartpen=restart,midstartpen=mid)[1].astype(np.float32)
     cache[key]=(np.minimum(flow,inc).astype(np.float32),st['cost'][lo:hi])
    ff,cc=cache[key]
    ac,rs,re=scanword_lookup_trace(cc,ids_by[w],ff,0.0)
    scans.append((float(ac),int(rs+lo),int(re+lo),lo,hi,dur,off))
  if not scans:continue
  best=max(scans,key=lambda z:z[0]);mean=float(np.mean([z[0] for z in scans]));pos=sum(z[0]>0 for z in scans)
  # Label by the scan-aligned interval rather than the lattice end alone: teacher
  # target intervals are TDT-quantized, while scan boundaries are acoustic estimates.
  good=any(w==rw and overlap(best[1],best[2],ra,rb)>=0.3 for rw,ra,rb in x['refs'])
  rows.append({'ii':ii,'row':rid,'word':w,'end':int(t),'rank':int(rank),'endcost':float(endcost),'score':best[0],'mean':mean,'positive_windows':pos,'start':best[1],'finish':best[2],'good':bool(good)})
 print('ROWOUT',ii,rid,'cand',len(rows),'prepare_scan_sec',round(time.time()-t0,2),flush=True)
 outpath=f'/tmp/lattice-ctxverify-{ii}.pkl';pickle.dump(rows,open(outpath,'wb'))
 allout.extend(rows)
if sel is None:pickle.dump(allout,open('/tmp/lattice-ctxverify-all.pkl','wb'))
# compact summary
for th in [0,20,50,100]:
 tp=sum(z['good'] and z['score']>=th for z in allout);fp=sum((not z['good']) and z['score']>=th for z in allout);fn=sum(z['good'] and z['score']<th for z in allout);tn=sum((not z['good']) and z['score']<th for z in allout)
 print('TH',th,'tp fp fn tn',tp,fp,fn,tn,flush=True)
for z in sorted(allout,key=lambda q:(q['ii'],q['end'])):
 print('CAND',z['ii'],z['row'],z['word'],z['end'],'rank',z['rank'],'score',round(z['score'],2),'mean',round(z['mean'],2),'posw',z['positive_windows'],'iv',z['start'],z['finish'],'good',z['good'],flush=True)
