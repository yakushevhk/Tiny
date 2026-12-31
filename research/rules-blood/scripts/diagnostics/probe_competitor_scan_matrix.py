# Wide fixed-window scan matrix for target fragments versus the broad antiwords
# actually hallucinated by local finite-state beam. This separates acoustic
# competition from beam insertion/LM artifacts.
import os,pickle,numpy as np
os.environ['TRIMREL']='1e-9'
exec(open('/tmp/probe_fast_verifier_notrim_batch.py').read().split('cases=')[0])
model=pickle.load(open('/tmp/triphone-gaussian-blanksplit22-combined16-adapttrain.pkl','rb'))
var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1
a=(model['mu'].astype(np.float32),(1/var).astype(np.float32),np.log(var).astype(np.float32),model['weights'].astype(np.float32),pmf['mu'].astype(np.float32),(1/np.maximum(pmf['var'],1e-5)).astype(np.float32),np.log(np.maximum(pmf['var'],1e-5)).astype(np.float32),pmf['weights'].astype(np.float32))
from fast_cascade_lib import prep_filler,build_lexicon
from scanword_lookup_lib import scanword_lookup_trace,flattened_state_costs
from context_phone_filler_lib import compile_context_loop,context_cost_matrix,context_loop_fast_cost
cm=pickle.load(open('/tmp/triphone-gaussian-blanksplit22-one-sided16-adapttrain.pkl','rb'))
pb2=np.load('/tmp/ruwiki-mfa-phone-bigram.npz');pindx={str(p):i for i,p in enumerate(pb2['phones'])}
ctxcomp=compile_context_loop(cm,(pindx,pb2['costs'].astype(np.float32)),per=2)
def scan_window(rid,words,lo,hi,bep=0.0):
 r=rows[rid];Z,ta=feat_ta(r);cand=[]
 for w in words:
  if w in entries and w not in cand:cand.append(w)
 miss=[w for w in words if w not in entries]
 lex=build_lexicon(cand,entries,model,pmf,per=2);cost=flattened_state_costs(Z,lex['cls'].astype(np.int64),lex['typ'].astype(np.int64),*a,bep)
 zz=Z[lo:hi];flow=prep_filler(prep(zz));ccost=context_cost_matrix(Z,ctxcomp);inc=context_loop_fast_cost(ccost[lo:hi],ctxcomp,phonepen=20,costscale=1.0,restartpen=1e6,midstartpen=1e6)[1].astype(np.float32)
 ff=np.minimum(flow,inc).astype(np.float32);cc=cost[lo:hi];out=[]
 for cj,w in enumerate(cand):
  ids=np.where(lex['wid']==cj)[0].astype(np.int64)
  ac,rs,re=scanword_lookup_trace(cc,ids,ff,0.0);out.append((round(float(ac),2),w,int(rs+lo),int(re+lo)))
 return sorted(out,reverse=True),miss
cases=[
 ('TRUE-vsem','ru-0011-1516',['всем','со','соседа','вся','се','семь'],420,490),
 ('TRUE-chto','ru-0003-1615',['что','сказал','колумб','с','што'],280,380),
 ('TRUE-etom-bylo','ru-0006-1587',['этом','было','сезоне','женился','полюса','он','с'],210,370),
 ('FALSE-vremya','ru-0011-1516',['время','уважением','умножения','серьёзностью','достоинством'],600,680),
 ('FALSE-oni','ru-0096-1531',['они','побережья','сербии','оао','старшего','или','восточного'],420,560),
 ('FALSE-byla','ru-0096-1531',['была','восточно','восточные','острова'],80,170),
 ('FALSE-bolshe','ru-0020-1622',['больше','буш','приветствовал','боли','роли','отметил','узел','по'],390,540),
]
for name,rid,words,lo,hi in cases:
 out,miss=scan_window(rid,words,lo,hi,0.0);print(name,out,'missing',miss,flush=True)
