# Fixed-reference forced segment scans versus free scan. This separates acoustic-model
# failure from oversegmentation/edge selection failure for long correct competitors.
import os,pickle,numpy as np
os.environ['TRIMREL']='1e-9'
exec(open('/tmp/probe_competitor_scan_matrix.py').read().split('\ncases=')[0])
from duration_scan_lib import scanword_duration
# refs from blank-aware teacher intervals printed in diagnostics
cases=[
 ('vsem','ru-0011-1516','всем',458,474),('uvazheniem','ru-0011-1516','уважением',614,674),
 ('vostochno','ru-0096-1531','восточно',94,158),('poberezhya','ru-0096-1531','побережья',490,550),
 ('privetstvoval','ru-0020-1622','приветствовал',450,530),('bolshe-free-region','ru-0020-1622','больше',406,434),
 ('bylo','ru-0006-1587','было',None,None),('chto','ru-0003-1615','что',None,None)]
# exact refs for было/что from prior positive scan controls are not printed here; use scan windows only for positive controls
for name,rid,w,ra,rb in cases:
 r=rows[rid];Z,ta=feat_ta(r);lex=build_lexicon([w],entries,model,pmf,per=2);ids=np.where(lex['wid']==0)[0].astype(np.int64);seq=lex['cls'][ids].astype(np.int64);typ=lex['typ'][ids].astype(np.int64)
 # context filler increment for the entire row once
 ccost=context_cost_matrix(Z,ctxcomp);incall=context_loop_fast_cost(ccost,ctxcomp,phonepen=20,costscale=1.0,restartpen=1e6,midstartpen=1e6)[1].astype(np.float32)
 if ra is None:
  print(name,'skip-no-ref',flush=True);continue
 zz=Z[ra:rb+1];flow=prep_filler(prep(zz));ff=np.minimum(flow,incall[ra:rb+1]).astype(np.float32)
 d=len(zz)
 out=scanword_duration(zz,seq,typ,a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],ff,d,d,0.0)
 print(name,'fixed',tuple(round(float(x),2) if isinstance(x,float) or hasattr(x,'dtype') else x for x in out[:3]),'cost',round(float(out[3]),2),'fill',round(float(ff.sum()),2),'len',d,flush=True)
