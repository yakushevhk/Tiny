# Validation-only explicit score-level reranking experiment: sparse decision trees / linear rules over DTW evidence.
# These are transparent train-derived rules, not neural inference. No heldout rows are used.
import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_causal_speech_rules as C
from build_rule_artifacts import dba
import importlib.util
spec=importlib.util.spec_from_file_location('HB','/home/ubuntu/repos/Tiny/research/rules-blood/scripts/build_hybrid_msw100_variance_rules.py');HB=importlib.util.module_from_spec(spec);spec.loader.exec_module(HB)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl')
t0=time.time();mean,scales=C.pooled_stats(rows);feats=[HB.speech_feature(x,mean,scales,.05) for x in rows]
labs=sorted(set(x['label'] for x in rows));templates=[]
for lab in labs:
 ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab]
 cen=dba([feats[i] for i in ids],iters=4);templates.append({'label':lab,'frames':cen,'variance':HB.template_variance(feats,ids,cen)})
print('templates sec',time.time()-t0,flush=True)
T,Tl=HB.packfixed([x['frames'] for x in templates],120);V,_=HB.packfixed([x['variance'] for x in templates],120)
tridx=[i for i,x in enumerate(rows) if x['split']=='train'];vaidx=[i for i,x in enumerate(rows) if x['split']=='validation']
ytr=np.array([labs.index(rows[i]['label']) for i in tridx]);yva=np.array([labs.index(rows[i]['label']) for i in vaidx])
Xtr,lenv=HB.packfixed([feats[i] for i in tridx],120);Str=HB.eval_weighted(Xtr,lenv,T,Tl,V,.3,8);print('train matrix',Str.shape,'sec',time.time()-t0,flush=True)
Xva,lenv=HB.packfixed([feats[i] for i in vaidx],120);Sva=HB.eval_weighted(Xva,lenv,T,Tl,V,.3,8)
def zrow(S):return (S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9)
def augment(S):
 Z=zrow(S);o=np.sort(S,1);oz=np.sort(Z,1)
 return np.concatenate([S,Z,o[:,:5],oz[:,:5],(o[:,1]-o[:,0])[:,None],(oz[:,1]-oz[:,0])[:,None]],1)
Atr=augment(Str);Ava=augment(Sva)
print('baseline train',np.mean(np.argmin(Str,1)==ytr),'validation',np.mean(np.argmin(Sva,1)==yva),'aug',Atr.shape,flush=True)
for depth in [2,3,4,5,6,8,10]:
 clf=DecisionTreeClassifier(max_depth=depth,min_samples_leaf=5,random_state=0)
 clf.fit(Atr,ytr);ptr=clf.predict(Atr);pva=clf.predict(Ava)
 print('tree',depth,'train',np.mean(ptr==ytr),'validation',np.mean(pva==yva),'leaves',clf.get_n_leaves(),flush=True)
# linear multinomial explicit low-dimensional evidence; standardized only using train rows
sc=StandardScaler().fit(Atr);Ltr=sc.transform(Atr);Lva=sc.transform(Ava)
for Creg in [.01,.1,1.0]:
 clf=LogisticRegression(C=Creg,max_iter=1000,multi_class='multinomial',n_jobs=4)
 clf.fit(Ltr,ytr);ptr=clf.predict(Ltr);pva=clf.predict(Lva)
 print('logistic',Creg,'train',np.mean(ptr==ytr),'validation',np.mean(pva==yva),flush=True)
np.savez('/tmp/msw100-alltrain-rerank-validation.npz',Str=Str,Sva=Sva,ytr=ytr,yva=yva,labs=np.array(labs))
