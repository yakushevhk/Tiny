# Filler phonepen calibration scan for long correct competitors vs short false fragments.
exec(open('/tmp/probe_competitor_scan_matrix.py').read().split('\ncases=')[0])
# local copy with configurable filler phone penalty
def scan_pp(rid,words,lo,hi,ppval):
 r=rows[rid];Z,ta=feat_ta(r);cand=[]
 for w in words:
  if w in entries and w not in cand:cand.append(w)
 lex=build_lexicon(cand,entries,model,pmf,per=2);cost=flattened_state_costs(Z,lex['cls'].astype(np.int64),lex['typ'].astype(np.int64),*a,0.0)
 zz=Z[lo:hi];flow=prep_filler(prep(zz));ccost=context_cost_matrix(Z,ctxcomp);inc=context_loop_fast_cost(ccost[lo:hi],ctxcomp,phonepen=ppval,costscale=1.0,restartpen=1e6,midstartpen=1e6)[1].astype(np.float32);ff=np.minimum(flow,inc).astype(np.float32);cc=cost[lo:hi];out=[]
 for cj,w in enumerate(cand):
  ids=np.where(lex['wid']==cj)[0].astype(np.int64);ac,rs,re=scanword_lookup_trace(cc,ids,ff,0.0);out.append((round(float(ac),2),w,int(rs+lo),int(re+lo)))
 return sorted(out,reverse=True)
cases=[('vremya','ru-0011-1516',['время','уважением','умножения'],600,680),('vost','ru-0096-1531',['была','восточно'],80,170),('oni','ru-0096-1531',['они','побережья'],420,560),('bolshe','ru-0020-1622',['больше','приветствовал'],390,540),('vsem','ru-0011-1516',['всем','семь','соседа'],420,490)]
for ppv in [0,20,50,100,200]:
 print('PP',ppv)
 for name,rid,words,lo,hi in cases:print(name,scan_pp(rid,words,lo,hi,ppv),flush=True)
