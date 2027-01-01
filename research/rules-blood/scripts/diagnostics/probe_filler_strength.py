# Controlled filler-strength sweep for scan verification on row1 true/false competitors.
import os,numpy as np,pickle,sys
os.environ['SELIDX']='1';os.environ['BEAMTAG']='fix01lowidx';os.environ['SCANLM']='/tmp/ruwiki-sparse-lm-fixed-top20000-alpha3.npz';os.environ['FULLVOCAB']='1';os.environ['VASCALE']='0.05';os.environ.setdefault('FORCEBACKOFF','one')
src=open('/tmp/eval_lattice_duration_verifier_broad.py').read().split('for ii in indices:')[0]
exec(src)
sys.path.insert(0,'/tmp')
from scanword_duration_lib import scanword_lookup_trace_dur_cost
st=prepare_candidates(pk,'ru-0006-1587',['сезоне']);Z=st['Z'];ctxcost=context_cost_matrix(Z,ctxcomp)
words=['сезоне','они','было','более','все','же','этом']
ends={'сезоне':318,'они':315,'было':341,'более':315,'все':274,'же':292,'этом':267}
# one lexicon for all words
ent2=dict(pk['entries']);lex=build_lexicon(words,ent2,model,pmf,per=2)
cost=flattened_state_costs(Z,lex['cls'].astype(np.int64),lex['typ'].astype(np.int64),*a,20.0)*ascale
for restart,mid in [(1e6,1e6),(30,1e6),(10,1e6),(0,1e6),(10,10),(0,0)]:
 print('FILLER restart mid',restart,mid)
 for w in words:
  ids=np.where(lex['wid']==words.index(w))[0].astype(np.int64);phonepos=(lex['depth'][ids]//2).astype(np.int64);nph=len(entries[w]);tend=ends[w]
  outs=[]
  for dur in sorted(set([max(12,6*nph),max(16,8*nph),max(20,10*nph)])):
   for off in (-5,0,5):
    bb=int(round(tend+off));aa=bb-dur;lo=max(0,aa-15);hi=min(len(Z),bb+16)
    zz=Z[lo:hi];flow=prep_filler(pk['prepfill'](zz))*ascale
    inc=context_loop_fast_cost(ctxcost[lo:hi],ctxcomp,phonepen=20.0,enter=0.0,costscale=ascale,restartpen=restart,midstartpen=mid)[1].astype(np.float32)
    ff=np.minimum(flow,inc).astype(np.float32);cc=cost[lo:hi]
    x=scanword_lookup_trace_dur_cost(cc,ids,phonepos,ff,nph);outs.append((float(x[0]),int(x[1]+lo),int(x[2]+lo),list(map(int,x[3]))))
  print(w,sorted(outs,reverse=True)[0])
