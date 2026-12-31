# Compare exact+one-sided lexical scan against prefix-tree-compatible left-context-only scan.
exec(open('/tmp/probe_scale_busha.py').read().split('\nfor sc in')[0])
def build_lexicon_left(vocab,entries,model,pmf,per=2):
 names=set(model['names']);ni={k:i for i,k in enumerate(model['names'])};nph=model['nphases'];pnames=pmf['names'];pni={k:i for i,k in enumerate(pnames)}
 cls=[];typ=[];wid=[];pos=[];depth=[];starts=[];ends=[];lens=[]
 for wi,w in enumerate(vocab):
  phones=[p.casefold() for p in entries[w]];st=len(cls);starts.append(st);dep=0
  for u,p in enumerate(phones):
   l='<w>' if u==0 else phones[u-1];basek=f'L|{l}|{p}';nn2=nph.get(basek,0);used=False
   qs1=sorted(set(int(round(x)) for x in np.linspace(0,nn2-1,min(per,nn2)))) if nn2 else []
   keys1=[basek+'#p'+str(q) for q in qs1]
   if keys1 and all(k in ni for k in keys1):
    for k in keys1:cls.append(ni[k]);typ.append(0);wid.append(wi);pos.append(u);depth.append(dep);dep+=1
    used=True
   if not used:
    pkeys=sorted([k for k in pnames if k.startswith(p+'#p')],key=lambda x:int(x.rsplit('#p',1)[1]))
    if not pkeys:continue
    qs2=sorted(set(int(round(x)) for x in np.linspace(0,len(pkeys)-1,min(per,len(pkeys)))))
    for k in (pkeys[q] for q in qs2):cls.append(pni[k]);typ.append(1);wid.append(wi);pos.append(u);depth.append(dep);dep+=1
  ends.append(len(cls)-1);lens.append(len(cls)-st)
 arr=lambda x,dtype=np.int32:np.array(x,dtype=dtype)
 return {'cls':arr(cls),'typ':arr(typ),'wid':arr(wid),'start':arr(starts),'end':arr(ends),'lens':arr(lens),'depth':arr(depth),'nstates':len(cls)}
def scan_mode(rid,words,lo,hi,sc,leftonly):
 r=rows[rid];Z,ta=feat_ta(r);cand=[]
 for w in words:
  if w in entries and w not in cand:cand.append(w)
 builder=build_lexicon_left if leftonly else build_lexicon
 lex=builder(cand,entries,model,pmf,per=2);cost=flattened_state_costs(Z,lex['cls'].astype(np.int64),lex['typ'].astype(np.int64),*a,0.0)*sc
 zz=Z[lo:hi];flow=prep_filler(prep(zz))*sc;ccost=context_cost_matrix(Z,ctxcomp);inc=context_loop_fast_cost(ccost[lo:hi],ctxcomp,phonepen=20,costscale=sc,restartpen=1e6,midstartpen=1e6)[1].astype(np.float32);ff=np.minimum(flow,inc).astype(np.float32);cc=cost[lo:hi];out=[]
 for cj,w in enumerate(cand):
  ids=np.where(lex['wid']==cj)[0].astype(np.int64);ac,rs,re=scanword_lookup_trace(cc,ids,ff,0.0);out.append((round(float(ac),2),w,int(rs+lo),int(re+lo)))
 return sorted(out,reverse=True)
cases=[('vost','ru-0096-1531',['была','восточно'],80,170),('oni','ru-0096-1531',['они','побережья'],420,560),('bolshe','ru-0020-1622',['больше','приветствовал'],390,540),('uv','ru-0011-1516',['время','уважением'],600,680)]
for left in [False,True]:
 print('LEFTONLY',left)
 for name,rid,words,lo,hi in cases:print(name,scan_mode(rid,words,lo,hi,0.05,left),flush=True)
