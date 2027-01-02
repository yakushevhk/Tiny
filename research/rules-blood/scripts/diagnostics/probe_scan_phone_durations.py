# Backtraced per-phone occupancy for scan hypotheses. This tests whether false
# target fragments are detectable through pathological phone stretching/compression
# rather than opaque acoustic score thresholds.
import os,pickle,numpy as np
os.environ['TRIMREL']='1e-9'
exec(open('/tmp/probe_competitor_scan_matrix.py').read().split('\ncases=')[0])
from scanword_duration_lib import scanword_lookup_trace_dur
def scan_dur(rid,w,lo,hi):
 r=rows[rid];Z,ta=feat_ta(r);lex=build_lexicon([w],entries,model,pmf,per=2);cost=flattened_state_costs(Z,lex['cls'].astype(np.int64),lex['typ'].astype(np.int64),*a,0.0)
 zz=Z[lo:hi];flow=prep_filler(prep(zz));ccost=context_cost_matrix(Z,ctxcomp);inc=context_loop_fast_cost(ccost[lo:hi],ctxcomp,phonepen=20,costscale=1.0,restartpen=1e6,midstartpen=1e6)[1].astype(np.float32);ff=np.minimum(flow,inc).astype(np.float32)
 ids=np.where(lex['wid']==0)[0].astype(np.int64);pp=(lex['depth'][ids]//2).astype(np.int64);nph=len(entries[w])
 ac,rs,re,dur=scanword_lookup_trace_dur(cost[lo:hi],ids,pp,ff,nph)
 return round(float(ac),2),int(rs+lo),int(re+lo),list(map(int,dur)),entries[w]
cases=[
 ('TRUE-vsem','ru-0011-1516','всем',420,490),('TRUE-sem','ru-0011-1516','семь',420,490),
 ('TRUE-chto','ru-0003-1615','что',280,380),
 ('TRUE-bylo','ru-0006-1587','было',210,370),('TRUE-etom','ru-0006-1587','этом',210,370),
 ('FALSE-vremya','ru-0011-1516','время',600,680),('CORRECT-uvazheniem','ru-0011-1516','уважением',600,680),
 ('FALSE-oni','ru-0096-1531','они',420,560),('CORRECT-poberezhya','ru-0096-1531','побережья',420,560),
 ('FALSE-byla','ru-0096-1531','была',80,170),('CORRECT-vostochno','ru-0096-1531','восточно',80,170),
 ('FALSE-bolshe','ru-0020-1622','больше',390,540),('CORRECT-privetstvoval','ru-0020-1622','приветствовал',390,540),
]
for x in cases:
 print(x[0],scan_dur(*x[1:]),flush=True)
