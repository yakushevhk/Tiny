# Validation-only causal normalization-rate ablation: EMA mean adaptation strength is a runtime-legit explicit frontend rule.
import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_causal_speech_rules as C
import importlib.util
spec=importlib.util.spec_from_file_location('HB','/home/ubuntu/repos/Tiny/research/rules-blood/scripts/build_hybrid_msw100_variance_rules.py');HB=importlib.util.module_from_spec(spec);spec.loader.exec_module(HB)
from build_rule_artifacts import dba
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl');mean,scales=C.pooled_stats(rows);validx=[i for i,x in enumerate(rows) if x['split']=='validation'];true=np.array([rows[i]['label'] for i in validx]);labs=sorted(set(x['label'] for x in rows));labix=np.array([labs.index(x) for x in true]);t0=time.time()
for alpha in [.02,.05,.1,.2,.4,1.0]:
 feats=[HB.speech_feature(x,mean,scales,alpha) for x in rows];templates=[];vars=[]
 for lab in labs:
  ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab];cen=dba([feats[i] for i in ids],iters=4);templates.append({'label':lab,'frames':cen});vars.append(HB.template_variance(feats,ids,cen))
 X,L=HB.packfixed([feats[i] for i in validx],120);T,TL=HB.packfixed([x['frames'] for x in templates],120);V,_=HB.packfixed(vars,120);S=HB.eval_weighted(X,L,T,TL,V,.3,8);acc=np.mean(np.argmin(S,1)==labix);top5=np.mean([labix[i] in np.argsort(S[i])[:5] for i in range(len(labix))])
 print('alpha',alpha,'acc',acc,'top5',top5,'sec',time.time()-t0,flush=True)
