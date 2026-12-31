# Oracle diagnostic: for top false accepts on target-free rows, does the correct
# broad transcript word win explicit calibrated acoustic competition in the same window?
import os,pickle,json,glob,numpy as np
os.environ['TRIMREL']='1e-9'
exec(open('/tmp/probe_fast_verifier_notrim_batch.py').read().split('cases=')[0])
from test_neighbor_oracle_competition import intervals
model=pickle.load(open('/tmp/triphone-gaussian-blanksplit22-combined16-adapttrain.pkl','rb'))
var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1
a=(model['mu'].astype(np.float32),(1/var).astype(np.float32),np.log(var).astype(np.float32),model['weights'].astype(np.float32),pmf['mu'].astype(np.float32),(1/np.maximum(pmf['var'],1e-5)).astype(np.float32),np.log(np.maximum(pmf['var'],1e-5)).astype(np.float32),pmf['weights'].astype(np.float32))
from fast_cascade_lib import prep_filler,build_lexicon
from scanword_lookup_lib import scanword_lookup_trace,flattened_state_costs
from context_phone_filler_lib import compile_context_loop,context_cost_matrix,context_loop_fast_cost
cm=pickle.load(open('/tmp/triphone-gaussian-blanksplit22-one-sided16-adapttrain.pkl','rb'))
pb2=np.load('/tmp/ruwiki-mfa-phone-bigram.npz');pindx={str(p):i for i,p in enumerate(pb2['phones'])}
ctxcomp=compile_context_loop(cm,(pindx,pb2['costs'].astype(np.float32)),per=2)
trace={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
def tints(row,ta):
 return [(w,int(round(ea*4-22-ta)),int(round(eb*4-22-ta))) for w,ea,eb in intervals(row,trace[row['id']])]
def scan_scale(rid,words,lo,hi,sc=0.05):
 r=rows[rid];Z,ta=feat_ta(r);cand=[]
 for w in words:
  if w in entries and w not in cand:cand.append(w)
 lex=build_lexicon(cand,entries,model,pmf,per=2);cost=flattened_state_costs(Z,lex['cls'].astype(np.int64),lex['typ'].astype(np.int64),*a,0.0)*sc
 zz=Z[lo:hi];flow=prep_filler(prep(zz))*sc;ccost=context_cost_matrix(Z,ctxcomp);inc=context_loop_fast_cost(ccost[lo:hi],ctxcomp,phonepen=20,costscale=sc,restartpen=1e6,midstartpen=1e6)[1].astype(np.float32);ff=np.minimum(flow,inc).astype(np.float32);cc=cost[lo:hi];out=[]
 for cj,w in enumerate(cand):
  ids=np.where(lex['wid']==cj)[0].astype(np.int64);ac,rs,re=scanword_lookup_trace(cc,ids,ff,0.0);out.append((round(float(ac),2),w,int(rs+lo),int(re+lo)))
 return sorted(out,reverse=True)
# target-free selection indices are 78..87; map them through beam pickles and verifier candidates
wins=[];total=0;missing=[]
for ii in range(78,88):
 fs=glob.glob(f'/tmp/beam-config-nbp20fullnt{ii}-*.pkl')
 if not fs:continue
 rid=pickle.load(open(fs[0],'rb'))['row'];cf=f'/tmp/lattice-durfullsc05-{ii}.pkl'
 if not os.path.exists(cf):continue
 cand=pickle.load(open(cf,'rb'));false=max(cand,key=lambda z:z['score']);r=rows[rid];Z,ta=feat_ta(r);ints=tints(r,ta)
 center=(false['start']+false['finish'])/2
 near=sorted(ints,key=lambda x:abs((x[1]+x[2])/2-center))[:3]
 true=near[0][0];lo=max(0,false['start']-70);hi=min(len(Z),false['finish']+90)
 # Compositional oracle control: concatenate the two nearest transcript words into
 # one explicit phone sequence. This tests whether a finite-state multiword path,
 # rather than any single broad word, explains the region better than the fragment.
 ws=[];seq=[]
 for ww,aa,bb in near[:2]:
  if ww in entries and ww not in ws:ws.append(ww);seq.extend(entries[ww])
 oname='<oracleseq>'
 if len(ws)>=2:
  entries[oname]=seq
 scanwords=[false['word'],true]+[x[0] for x in near[1:]]+([oname] if len(ws)>=2 else [])
 res=scan_scale(rid,scanwords,lo,hi,0.05)
 print(ii,rid,'false',false['word'],round(false['score'],2),false['start'],false['finish'],'near',near,'scan',res,flush=True)
 if true not in entries:missing.append(true);continue
 total+=1;wins.append(bool(res and res[0][1] in (true,'<oracleseq>')))
print('oracle correct broad wins',sum(wins),'/',total,'missing',missing,flush=True)
