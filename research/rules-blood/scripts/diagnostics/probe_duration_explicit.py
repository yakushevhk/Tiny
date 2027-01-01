# Compare free self-loop scan with explicit empirical-duration scan on row1 fragments.
import os,numpy as np,pickle,sys
os.environ['SELIDX']='1';os.environ['BEAMTAG']='fix01lowidx';os.environ['SCANLM']='/tmp/ruwiki-sparse-lm-fixed-top20000-alpha3.npz';os.environ['FULLVOCAB']='1';os.environ['VASCALE']='0.05';os.environ.setdefault('FORCEBACKOFF','one')
src=open('/tmp/eval_lattice_duration_verifier_broad.py').read().split('for ii in indices:')[0]
exec(src)
sys.path.insert(0,'/tmp')
from scanword_duration_lib import scanword_lookup_trace_dur_cost
from scanword_duration_explicit_lib import scanword_lookup_duration_explicit,duration_cost_matrix
from explicit_russian_g2p import variants as g2pvars
durstats=pickle.load(open('/tmp/fleurs-phone-durations-acoustic-aligned-r2.pkl','rb'))['phones']
st=prepare_candidates(pk,'ru-0006-1587',['сезоне']);Z=st['Z'];ctxcost=context_cost_matrix(Z,ctxcomp)
def scanseq(seq,tend,label):
 ent2=dict(pk['entries']);ent2['<VAR>']=seq
 lex=build_lexicon(['<VAR>'],ent2,model,pmf,per=2)
 cost=flattened_state_costs(Z,lex['cls'].astype(np.int64),lex['typ'].astype(np.int64),*a,20.0)*ascale
 ids=np.where(lex['wid']==0)[0].astype(np.int64);phonepos=(lex['depth'][ids]//2).astype(np.int64)
 dm=duration_cost_matrix(seq,durstats,32)
 outs=[];outs2=[];nph=len(seq)
 for dur in sorted(set([max(10,4*nph),max(12,5*nph),max(14,6*nph)])):
  for off in (-5,0,5):
   bb=int(round(tend+off));aa=bb-dur;lo=max(0,aa-15);hi=min(len(Z),bb+16)
   zz=Z[lo:hi];flow=prep_filler(pk['prepfill'](zz))*ascale
   inc=context_loop_fast_cost(ctxcost[lo:hi],ctxcomp,phonepen=20.0,enter=0.0,costscale=ascale,restartpen=1e6,midstartpen=1e6)[1].astype(np.float32)
   ff=np.minimum(flow,inc).astype(np.float32);cc=cost[lo:hi]
   x=scanword_lookup_trace_dur_cost(cc,ids,phonepos,ff,nph);outs.append((float(x[0]),int(x[1]+lo),int(x[2]+lo),list(map(int,x[3]))))
   y=scanword_lookup_duration_explicit(cc,ids,phonepos,ff,dm);outs2.append((float(y[0]),int(y[1]+lo),int(y[2]+lo),list(map(int,y[3]))))
 print(label,'old',sorted(outs,reverse=True)[0],'newdur',sorted(outs2,reverse=True)[0])
for word in ['сезоне','все','же','более','было']:
 print('WORD',word)
 scanseq(entries[word],{'сезоне':329,'все':283,'же':309,'более':329,'было':346}[word],word+'-canon')
print('WORD сезоне reduced')
scanseq(g2pvars('сезоне')[-1],329,'сезоне-reduced')
