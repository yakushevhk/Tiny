# Validation-only causal delta+delta-acceleration probe on exact runtime-order speech features.
import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
from build_rule_artifacts import dba
import importlib.util
spec=importlib.util.spec_from_file_location('HB','/home/ubuntu/repos/Tiny/research/rules-blood/scripts/build_hybrid_msw100_variance_rules.py');HB=importlib.util.module_from_spec(spec);spec.loader.exec_module(HB)
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
t0=time.time();mean,scales=__import__('build_msw_causal_speech_rules').pooled_stats(rows)
base=[HB.speech_feature(x,mean,scales,.05) for x in rows]
def addacc(f):
 d=f[:,15:28];a=np.zeros_like(d);a[1:]=d[1:]-d[:-1];return np.concatenate([f,.5*a],axis=1)
def addacc2(f):
 d=f[:,15:28];a=np.zeros_like(d);a[1:]=d[1:]-d[:-1];return np.concatenate([f,a],axis=1)
for name,fn in [('base',lambda x:x),('acc_half',addacc),('acc_full',addacc2)]:
 feats=[fn(x) for x in base];templates=[];vars=[]
 for lab in sorted(set(x['label'] for x in rows)):
  ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab];cen=dba([feats[i] for i in ids],iters=4);templates.append({'label':lab,'frames':cen});vars.append(HB.template_variance(feats,ids,cen))
 validx=[i for i,x in enumerate(rows) if x['split']=='validation'];true=[rows[i]['label'] for i in validx];labs=[x['label'] for x in templates]
 X,Xl=HB.packfixed([feats[i] for i in validx],120);T,Tl=HB.packfixed([x['frames'] for x in templates],120);V,_=HB.packfixed(vars,120)
 S=HB.eval_weighted(X,Xl,T,Tl,V,.3,8);pred=np.argmin(S,1);acc=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);top5=sum(true[i] in [labs[x] for x in np.argsort(S[i])[:5]] for i in range(len(true)))/len(true)
 print(name,acc,'top5',top5,'dim',feats[0].shape[1],'sec',time.time()-t0,flush=True)
 if name=='acc_half':np.savez('/tmp/msw100-speech-acc-validation.npz',S=S,labs=np.array(labs),true=np.array(true))
