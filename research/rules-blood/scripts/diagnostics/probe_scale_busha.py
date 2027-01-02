# Explicit-G2P antiword competition at calibrated acoustic scale.
exec(open('/tmp/probe_competitor_scan_matrix.py').read().split('\ncases=')[0])
entries['буша']=['b','u','ʂ','ə']
entries['буш']=['b','u','ʂ']
def scan_scale(rid,words,lo,hi,sc):
 r=rows[rid];Z,ta=feat_ta(r);cand=[]
 for w in words:
  if w in entries and w not in cand:cand.append(w)
 lex=build_lexicon(cand,entries,model,pmf,per=2);cost=flattened_state_costs(Z,lex['cls'].astype(np.int64),lex['typ'].astype(np.int64),*a,0.0)*sc
 zz=Z[lo:hi];flow=prep_filler(prep(zz))*sc;ccost=context_cost_matrix(Z,ctxcomp);inc=context_loop_fast_cost(ccost[lo:hi],ctxcomp,phonepen=20,costscale=sc,restartpen=1e6,midstartpen=1e6)[1].astype(np.float32);ff=np.minimum(flow,inc).astype(np.float32);cc=cost[lo:hi];out=[]
 for cj,w in enumerate(cand):
  ids=np.where(lex['wid']==cj)[0].astype(np.int64);ac,rs,re=scanword_lookup_trace(cc,ids,ff,0.0);out.append((round(float(ac),2),w,int(rs+lo),int(re+lo)))
 return sorted(out,reverse=True)
for sc in [1.0,0.2,0.1,0.05]:
 print('SC',sc,scan_scale('ru-0020-1622',['больше','приветствовал','буша','буш'],390,540,sc),flush=True)
