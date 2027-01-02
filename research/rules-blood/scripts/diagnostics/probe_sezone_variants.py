# filler-normalized scan probe for explicit сезоне pronunciation variants, row1
import os,numpy as np,pickle,sys
os.environ['SELIDX']='1';os.environ['BEAMTAG']='fix01lowidx';os.environ['SCANLM']='/tmp/ruwiki-sparse-lm-fixed-top20000-alpha3.npz';os.environ['FULLVOCAB']='1';os.environ['VASCALE']='0.05';os.environ.setdefault('FORCEBACKOFF','one')
src=open('/tmp/eval_lattice_duration_verifier_broad.py').read().split('for ii in indices:')[0]
exec(src)
sys.path.insert(0,'/tmp')
from explicit_russian_g2p import variants
from scanword_duration_lib import scanword_lookup_trace_dur_cost
st=prepare_candidates(pk,'ru-0006-1587',['сезоне']);ctxcost=context_cost_matrix(st['Z'],ctxcomp)
for vi,seq in enumerate(variants('сезоне')):
 ent2=dict(pk['entries']);ent2['<VAR>']=seq
 lex=build_lexicon(['<VAR>'],ent2,model,pmf,per=2)
 cost=flattened_state_costs(st['Z'],lex['cls'].astype(np.int64),lex['typ'].astype(np.int64),*a,20.0)*ascale
 ids=np.where(lex['wid']==0)[0].astype(np.int64);phonepos=(lex['depth'][ids]//2).astype(np.int64)
 scans=[];nph=len(seq)
 for t in [318,329]:
  for dur in sorted(set([max(10,4*nph),max(12,5*nph),max(14,6*nph)])):
   for off in (-5,0,5):
    bb=int(round(t+off));aa=bb-dur;lo=max(0,aa-15);hi=min(len(st['Z']),bb+16)
    zz=st['Z'][lo:hi];flow=prep_filler(pk['prepfill'](zz))*ascale
    inc=context_loop_fast_cost(ctxcost[lo:hi],ctxcomp,phonepen=20.0,enter=0.0,costscale=ascale,restartpen=1e6,midstartpen=1e6)[1].astype(np.float32)
    ff=np.minimum(flow,inc).astype(np.float32);cc=cost[lo:hi]
    ac,rs,re,odur,pcost,pfill=scanword_lookup_trace_dur_cost(cc,ids,phonepos,ff,len(seq))
    scans.append((float(ac),int(rs+lo),int(re+lo),list(map(int,odur)),list(map(lambda x:round(float(x),1),np.asarray(pfill)-np.asarray(pcost)))))
 print('VAR',vi,' '.join(seq),sorted(scans,reverse=True)[:3])
