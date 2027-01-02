# Validation-only expanded licensed train-speaker experiment. Validation/heldout rows must remain unchanged.
import sys,json,numpy as np,time,collections
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_causal_speech_rules as C
from build_rule_artifacts import dba,dba_clusters
import importlib.util
spec=importlib.util.spec_from_file_location('HB','/home/ubuntu/repos/Tiny/research/rules-blood/scripts/build_hybrid_msw100_variance_rules.py');HB=importlib.util.module_from_spec(spec);spec.loader.exec_module(HB)
old=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl')
for sp in ['validation','heldout']:
 a=sorted(x['id'] for x in old if x['split']==sp);b=sorted(x['id'] for x in rows if x['split']==sp)
 ao=[x['id'] for x in old if x['split']==sp];bo=[x['id'] for x in rows if x['split']==sp]
 print(sp,'unchanged',a==b,'ordered',ao==bo,len(b),flush=True)
 if a!=b or ao!=bo:raise SystemExit('locked validation/heldout changed')
print('rows',len(rows),'train',sum(x['split']=='train' for x in rows),collections.Counter(x['split'] for x in rows),flush=True)
t0=time.time();mean,scales=C.pooled_stats(rows);feats=[HB.speech_feature(x,mean,scales,.05) for x in rows]
print('features sec',time.time()-t0,flush=True)
validx=[i for i,x in enumerate(rows) if x['split']=='validation'];true=[rows[i]['label'] for i in validx];labs=sorted(set(x['label'] for x in rows));X,Xl=HB.packfixed([feats[i] for i in validx],120)
zt=np.load('/tmp/msw100-teacher-var-validation.npz',allow_pickle=True);St=zt['S']
for k in [1,2,3]:
 templates=[]
 for lab in labs:
  ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab]
  if k==1:parts=[(dba([feats[i] for i in ids],iters=4),ids)]
  else:parts=dba_clusters([feats[i] for i in ids],k,iters=3)
  for pi,(cen,mempos) in enumerate(parts):
   mem=[ids[j] for j in mempos] if k>1 else ids
   templates.append({'label':lab,'frames':cen,'variance':HB.template_variance(feats,mem,cen)})
 T,Tl=HB.packfixed([x['frames'] for x in templates],120);V,_=HB.packfixed([x['variance'] for x in templates],120)
 # Label score is min across prototypes of same label.
 Sproto=HB.eval_weighted(X,Xl,T,Tl,V,.3,8)
 tlabels=[x['label'] for x in templates];S=np.full((len(validx),len(labs)),1e9)
 for j,lab in enumerate(labs):
  ix=[q for q,z in enumerate(tlabels) if z==lab];S[:,j]=Sproto[:,ix].min(1)
 pred=np.argmin(S,1);acc=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);top5=sum(true[i] in [labs[x] for x in np.argsort(S[i])[:5]] for i in range(len(true)))/len(true)
 res=[]
 for w in [.2,.25,.3,.35,.4]:
  Zs=(S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9);Zt=(St-St.mean(1,keepdims=True))/(St.std(1,keepdims=True)+1e-9);Z=(1-w)*Zs+w*Zt
  pred=np.argmin(Z,1);acc2=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);res.append((acc2,w))
 print('k',k,'templates',len(templates),'acc',acc,'top5',top5,'combo',sorted(res,reverse=True)[:3],'sec',time.time()-t0,flush=True)
 np.savez(f'/tmp/msw100-alltrain-k{k}-validation.npz',S=S,labs=np.array(labs),true=np.array(true))
