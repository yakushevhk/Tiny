# Per-phone acoustic-cost backtrace for hard correct competitors.
exec(open('/tmp/probe_competitor_scan_matrix.py').read().split('\ncases=')[0])
from scanword_duration_lib import scanword_lookup_trace_dur_cost
def scan_pc(rid,w,lo,hi):
 r=rows[rid];Z,ta=feat_ta(r);lex=build_lexicon([w],entries,model,pmf,per=2);cost=flattened_state_costs(Z,lex['cls'].astype(np.int64),lex['typ'].astype(np.int64),*a,0.0)
 zz=Z[lo:hi];flow=prep_filler(prep(zz));ccost=context_cost_matrix(Z,ctxcomp);inc=context_loop_fast_cost(ccost[lo:hi],ctxcomp,phonepen=20,costscale=1.0,restartpen=1e6,midstartpen=1e6)[1].astype(np.float32);ff=np.minimum(flow,inc).astype(np.float32)
 ids=np.where(lex['wid']==0)[0].astype(np.int64);pp=(lex['depth'][ids]//2).astype(np.int64);nph=len(entries[w])
 ac,rs,re,dur,pc=scanword_lookup_trace_dur_cost(cost[lo:hi],ids,pp,ff,nph)
 return {'score':float(ac),'span':(int(rs+lo),int(re+lo)),'phones':entries[w],'dur':list(map(int,dur)),'cost':[round(float(x),1) for x in pc],'mean':[round(float(x)/max(1,int(d)),2) for x,d in zip(pc,dur)],'fillmean':round(float(ff[rs:re+1].mean()),2)}
for name,rid,w,lo,hi in [
 ('pri','ru-0020-1622','приветствовал',390,540),('pob','ru-0096-1531','побережья',420,560),('uv','ru-0011-1516','уважением',600,680),('vost','ru-0096-1531','восточно',80,170),('vse','ru-0287-1650','все',740,830),('rek','ru-0287-1650','рек',740,830)]:
 print(name,scan_pc(rid,w,lo,hi),flush=True)
