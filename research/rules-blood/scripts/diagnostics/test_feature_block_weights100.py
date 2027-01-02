# Validation-only sweep of explicit feature-block weights in causal speech DTW.
import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_causal_speech_rules as C
from build_rule_artifacts import dba
import importlib.util
spec=importlib.util.spec_from_file_location('HB','/home/ubuntu/repos/Tiny/research/rules-blood/scripts/build_hybrid_msw100_variance_rules.py');HB=importlib.util.module_from_spec(spec);spec.loader.exec_module(HB)
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
t0=time.time();mean,scales=C.pooled_stats(rows);base=[HB.speech_feature(x,mean,scales,.05) for x in rows]
def weighted(f,dw,ew):
 z=f.copy();z[:,13:15]*=ew/.5;z[:,15:28]*=dw;return z
validx=[i for i,x in enumerate(rows) if x['split']=='validation'];true=[rows[i]['label'] for i in validx];labs=sorted(set(x['label'] for x in rows))
zt=np.load('/tmp/msw100-teacher-var-validation.npz',allow_pickle=True);St=zt['S']
for dw,ew in [(1,.5),(.5,.5),(1.5,.5),(2,.5),(1,.25),(1,1),(1.5,.25)]:
 feats=[weighted(x,dw,ew) for x in base];templates=[];vars=[]
 for lab in labs:
  ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab];cen=dba([feats[i] for i in ids],iters=4);templates.append({'label':lab,'frames':cen});vars.append(HB.template_variance(feats,ids,cen))
 X,Xl=HB.packfixed([feats[i] for i in validx],120);T,Tl=HB.packfixed([x['frames'] for x in templates],120);V,_=HB.packfixed(vars,120)
 S=HB.eval_weighted(X,Xl,T,Tl,V,.3,8);pred=np.argmin(S,1);acc=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);top5=sum(true[i] in [labs[x] for x in np.argsort(S[i])[:5]] for i in range(len(true)))/len(true)
 res=[]
 for w in [.2,.25,.3,.35]:
  Zs=(S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9);Zt=(St-St.mean(1,keepdims=True))/(St.std(1,keepdims=True)+1e-9);Z=(1-w)*Zs+w*Zt
  pred=np.argmin(Z,1);acc2=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);res.append((acc2,w))
 print('dw',dw,'ew',ew,'acc',acc,'top5',top5,'combo',sorted(res,reverse=True)[:2],'sec',time.time()-t0,flush=True)
