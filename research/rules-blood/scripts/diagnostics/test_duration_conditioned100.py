# Validation-only duration-conditioned explicit prototypes. Fast/slow acoustic reduction is modeled
# as separate train-derived DTW prototypes rather than by hidden ML inference.
import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_causal_speech_rules as C
from build_rule_artifacts import dba,readwav
from msc_features import frames_from_pcm,CEP
import importlib.util
spec=importlib.util.spec_from_file_location('HB','/home/ubuntu/repos/Tiny/research/rules-blood/scripts/build_hybrid_msw100_variance_rules.py');HB=importlib.util.module_from_spec(spec);spec.loader.exec_module(HB)
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl')
t0=time.time();mean,scales=C.pooled_stats(rows);feats=[HB.speech_feature(x,mean,scales,.05) for x in rows]
def dur(x):
 f=frames_from_pcm(readwav(x['path']));e=f[:,CEP];ids=np.where(e>=e.max()+np.log(.02))[0];return (ids[-1]-ids[0]+1)*.01
durs=np.array([dur(x) for x in rows]);print('features+durations sec',time.time()-t0,flush=True)
labs=sorted(set(x['label'] for x in rows));validx=[i for i,x in enumerate(rows) if x['split']=='validation'];true=[rows[i]['label'] for i in validx];X,Xl=HB.packfixed([feats[i] for i in validx],120)
zt=np.load('/tmp/msw100-teacher-var-validation.npz',allow_pickle=True);St=zt['S']
def score_templates(templates):
 T,Tl=HB.packfixed([x['frames'] for x in templates],120);V,_=HB.packfixed([x['variance'] for x in templates],120);Sp=HB.eval_weighted(X,Xl,T,Tl,V,.3,8)
 S=np.full((len(validx),len(labs)),1e9)
 for j,lab in enumerate(labs):
  ix=[q for q,x in enumerate(templates) if x['label']==lab];S[:,j]=Sp[:,ix].min(1)
 return S
def evaluate(S,tag):
 pred=np.argmin(S,1);acc=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);top5=sum(true[i] in [labs[x] for x in np.argsort(S[i])[:5]] for i in range(len(true)))/len(true)
 res=[]
 for w in [.2,.25,.3,.35,.4]:
  Zs=(S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9);Zt=(St-St.mean(1,keepdims=True))/(St.std(1,keepdims=True)+1e-9);Z=(1-w)*Zs+w*Zt
  pr=np.argmin(Z,1);res.append((sum(true[i]==labs[j] for i,j in enumerate(pr))/len(true),w))
 print(tag,'acc',acc,'top5',top5,'combo',sorted(res,reverse=True)[:3],'sec',time.time()-t0,flush=True)
 return S
# baseline rebuild exact k1
base=[]
for lab in labs:
 ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab]
 cen=dba([feats[i] for i in ids],iters=4);base.append({'label':lab,'frames':cen,'variance':HB.template_variance(feats,ids,cen)})
evaluate(score_templates(base),'baseline')
for edges in [[.22,.35],[.2,.3,.4],[.25],[.18,.25,.35]]:
 templates=[];counts=[]
 for lab in labs:
  idsall=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab]
  bins=[];prev=0
  for e in edges+[999]:
   ids=[i for i in idsall if durs[i]>=prev and durs[i]<e];bins.append((prev,e,ids));prev=e
  # keep nonempty bins; singleton bins still useful as exact explicit prototypes
  for bi,(lo,hi,ids) in enumerate(bins):
   if len(ids)<3:continue
   cen=dba([feats[i] for i in ids],iters=4);templates.append({'label':lab,'frames':cen,'variance':HB.template_variance(feats,ids,cen),'bin':bi,'lo':lo,'hi':hi,'count':len(ids)});counts.append(len(ids))
 print('edges',edges,'templates',len(templates),'count q',np.quantile(counts,[0,.5,1]),flush=True)
 S=evaluate(score_templates(templates),'duration'+str(edges))
 np.savez('/tmp/msw100-duration'+str(len(edges)+1)+'-validation.npz',S=S,labs=np.array(labs),true=np.array(true),durs=durs[validx])
