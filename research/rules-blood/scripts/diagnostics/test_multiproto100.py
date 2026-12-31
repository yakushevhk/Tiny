# Validation-only multi-prototype whole-word DTW experiment on exact causal features.
import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_causal_speech_rules as C
from build_rule_artifacts import dba,dba_clusters
import importlib.util
spec=importlib.util.spec_from_file_location('HB','/home/ubuntu/repos/Tiny/research/rules-blood/scripts/build_hybrid_msw100_variance_rules.py');HB=importlib.util.module_from_spec(spec);spec.loader.exec_module(HB)
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
t0=time.time();mean,scales=C.pooled_stats(rows);feats=[HB.speech_feature(x,mean,scales,.05) for x in rows]
validx=[i for i,x in enumerate(rows) if x['split']=='validation'];true=[rows[i]['label'] for i in validx];X,Xl=HB.packfixed([feats[i] for i in validx],120)
for k in [1,2,3]:
 templates=[];vars=[]
 for lab in sorted(set(x['label'] for x in rows)):
  ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab];local=[feats[i] for i in ids]
  for cen,mem in dba_clusters(local,k,iters=4):
   gids=[ids[z] for z in mem];templates.append({'label':lab,'frames':cen});vars.append(HB.template_variance(feats,gids,cen))
 # collapse scores by label after evaluating all prototypes
 T,Tl=HB.packfixed([x['frames'] for x in templates],140);V,_=HB.packfixed(vars,140);tlabs=[x['label'] for x in templates]
 Sall=HB.eval_weighted(X,Xl,T,Tl,V,.3,8)
 labs=sorted(set(x['label'] for x in rows));S=np.full((len(validx),len(labs)),1e100)
 for j,lab in enumerate(tlabs):
  li=labs.index(lab);S[:,li]=np.minimum(S[:,li],Sall[:,j])
 pred=np.argmin(S,1);acc=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);top5=sum(true[i] in [labs[x] for x in np.argsort(S[i])[:5]] for i in range(len(true)))/len(true)
 print('k',k,'templates',len(templates),'acc',acc,'top5',top5,'sec',time.time()-t0,flush=True)
 # fusion with teacher variance matrix
 zt=np.load('/tmp/msw100-teacher-var-validation.npz',allow_pickle=True);St=zt['S'];res=[]
 for w in np.linspace(.1,.4,13):
  Zs=(S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9);Zt=(St-St.mean(1,keepdims=True))/(St.std(1,keepdims=True)+1e-9);Z=(1-w)*Zs+w*Zt
  pred=np.argmin(Z,1);acc2=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);res.append((acc2,float(w)))
 print(' k',k,'combo',sorted(res,reverse=True)[:4],flush=True)
