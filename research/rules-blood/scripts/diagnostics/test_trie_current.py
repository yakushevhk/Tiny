# Current ctx2/one-sided prefix-trie beam validation with corrected filler/LM artifacts.
import os,sys,pickle,numpy as np,time,json
sys.path.insert(0,'/tmp')
os.environ.setdefault('BOUNDBACK','1')
os.environ.setdefault('FORCEBACKOFF','one')
import row_duration_scan_lib
import probe_boundback_scan as pb
from trie_beam_fast_lib import build_trie_lexicon,build_trie_context_lexicon,decode_trie_fc
from test_continuous_unigram_beam import emissions_lexicon
vi=int(os.environ.get('ROW','0'));sp=vi
lm=dict(np.load(os.environ.get('TRIELM','/tmp/ruwiki-sparse-lm-fixed-top20000-alpha3.npz')))
vocab=list(map(str,lm['vocab']))
# entries are already aligned with fixed top20k vocab in probe_boundback_scan.
entries={w:pb.g['entries'][w] for w in vocab if w in pb.g['entries']}
# Optional numerals/OOV additions can be injected later through explicit G2P.
t0=time.time();lex=(build_trie_context_lexicon if os.environ.get('CTXTTRIE','0')=='1' else build_trie_lexicon)(vocab,entries,pb.g['model'],pb.g['pmf'],per=2)
print('lex',lex['nstates'],lex['nnodes'],'buildsec',round(time.time()-t0,2),flush=True)

# Explicit empirical word-duration model. Prefer observed continuous word stats;
# fallback is a transparent regression from phone inventory, with wide variance
# because continuous reduction and alignment quantization make durations uncertain.
wstats=pickle.load(open('/tmp/fleurs-word-durations-continuous.pkl','rb'))['words']
phstats=pickle.load(open('/tmp/fleurs-phone-duration-stats-blanksplit22.pkl','rb'))['phones']
dm=[];ds=[]
for w in vocab:
 x=wstats.get(w)
 if x and x.get('n',0)>=3:
  mu=float(x['mean']);sd=max(8.0,float(x.get('std',0.0)),mu*0.25)
 else:
  ph=entries.get(w,[]);pest=sum(phstats.get(str(p).casefold(),{'mean':8.0})['mean'] for p in ph)
  mu=max(10.0,10.69659492-2.08842865*len(ph)+0.98702155*pest);sd=max(12.0,mu*0.3)
 dm.append(mu);ds.append(sd)
dm=np.array(dm,dtype=np.float32);ds=np.array(ds,dtype=np.float32)
dmin=[];dmax=[]
for w in vocab:
 x=wstats.get(w)
 tight=os.environ.get('HARDTIGHT','0')=='1'
 if x and x.get('n',0)>=(3 if not tight else 2):
  lo=max(4.0,float(x.get('q10',x['mean']))-(4.0 if tight else 12.0));hi=float(x.get('q90',x['mean']))+(8.0 if tight else 24.0)
 else:
  mu=float(dm[len(dmin)]);lo=max(4.0,mu*(0.65 if tight else 0.5));hi=mu*(1.25 if tight else 1.6)+(8.0 if tight else 20.0)
 dmin.append(lo);dmax.append(hi)
dmin=np.array(dmin,dtype=np.float32);dmax=np.array(dmax,dtype=np.float32)

row=row_duration_scan_lib.build_row(sp,['что'])
Z=row['Z'];fc=row['ff'];ascale=pb.g['ascale']
t0=time.time();emi,emap=emissions_lexicon(Z,lex,*pb.g['a']);emi=(emi*ascale).astype(np.float32)
print('emisshape',emi.shape,'prepsec',round(time.time()-t0,2),'fc',fc.shape,flush=True)
t0=time.time();fh,endnow,localnow,startnow,bptr,fwill,startsrc,events,finalcost=decode_trie_fc(emi,fc,lex,lm,wip=float(os.environ.get('WIP','20')),fp=float(os.environ.get('FP','0')),enter=float(os.environ.get('ENTER','0')),exitp=float(os.environ.get('EXITP','0')),lmscale=float(os.environ.get('LMS','0')),advpen=float(os.environ.get('ADVPEN','0')),emap=emap,occpen=float(os.environ.get('OCC','0')),durmean=dm,durstd=ds,durpen=float(os.environ.get('DPEN','0')),durmin=(dmin if os.environ.get('HARDDUR','0')=='1' else None),durmax=(dmax if os.environ.get('HARDDUR','0')=='1' else None))
print('decode sec',round(time.time()-t0,2),'endnow',endnow.shape,'events',len(events),'final',float(finalcost),flush=True)
out=f"/tmp/triecur-{sp}-wip{os.environ.get('WIP','20')}-lms{os.environ.get('LMS','0')}-dpen{os.environ.get('DPEN','0')}-hd{os.environ.get('HARDDUR','0')}-ct{os.environ.get('CTXTTRIE','0')}-occ{os.environ.get('OCC','0')}-adv{os.environ.get('ADVPEN','0')}-ht{os.environ.get('HARDTIGHT','0')}.pkl"
pickle.dump({'row':row['st']['row']['id'],'sp':sp,'endnow':endnow,'localnow':localnow,'startnow':startnow,'fc':fc,'fhist':fh,'vocab':vocab,'events':events,'finalcost':float(finalcost),'durmean':dm,'durstd':ds,'config':dict(os.environ)},open(out,'wb'))
print('saved',out,flush=True)
