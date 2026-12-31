# Acoustic-scale calibration scan. Overlapping 13-frame context windows make raw
# Gaussian evidence statistically dependent; scaling emissions while keeping explicit
# phone-transition penalties unscaled is the correct finite-state calibration test.
exec(open('/tmp/probe_competitor_scan_matrix.py').read().split('\ncases=')[0])
def scan_scale(rid,words,lo,hi,sc):
 r=rows[rid];Z,ta=feat_ta(r);cand=[]
 for w in words:
  if w in entries and w not in cand:cand.append(w)
 lex=build_lexicon(cand,entries,model,pmf,per=2);cost=flattened_state_costs(Z,lex['cls'].astype(np.int64),lex['typ'].astype(np.int64),*a,0.0)*sc
 zz=Z[lo:hi];flow=prep_filler(prep(zz))*sc;ccost=context_cost_matrix(Z,ctxcomp);inc=context_loop_fast_cost(ccost[lo:hi],ctxcomp,phonepen=20,costscale=sc,restartpen=1e6,midstartpen=1e6)[1].astype(np.float32);ff=np.minimum(flow,inc).astype(np.float32);cc=cost[lo:hi];out=[]
 for cj,w in enumerate(cand):
  ids=np.where(lex['wid']==cj)[0].astype(np.int64);ac,rs,re=scanword_lookup_trace(cc,ids,ff,0.0);out.append((round(float(ac),2),w,int(rs+lo),int(re+lo)))
 return sorted(out,reverse=True)
cases=[('vremya','ru-0011-1516',['время','уважением','умножения'],600,680),('vost','ru-0096-1531',['была','восточно'],80,170),('oni','ru-0096-1531',['они','побережья'],420,560),('bolshe','ru-0020-1622',['больше','приветствовал'],390,540),('vsem','ru-0011-1516',['всем','семь','соседа'],420,490),('truebasic','ru-0006-1587',['этом','было','сезоне','женился'],210,370)]
for sc in [1.0,0.2,0.1,0.05]:
 print('SCALE',sc)
 for name,rid,words,lo,hi in cases:print(name,scan_scale(rid,words,lo,hi,sc),flush=True)
