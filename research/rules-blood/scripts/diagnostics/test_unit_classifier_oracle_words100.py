# Oracle-boundary ceiling for discriminative segment-unit classifiers: can piece/phone-unit scores
# identify the word if teacher segmentation is supplied? This decides whether segmental decoding is worth implementing.
import sys,json,numpy as np,collections,pickle
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
import build_msw_teacher_rules as TM
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
OUT='/home/ubuntu/repos/Tiny/research/rules-blood';B.uv_detail=TM.uv_detail_loose_energy
rows=[json.loads(x) for x in open(OUT+'/data/msw-ru-100-train80-manifest.jsonl')]
# use cached feature representation and extraction routine from segment classifier script
z=np.load('/tmp/msw100-unit-segment-data.npz',allow_pickle=True);Xtr,ytr,Xva,yva=z['Xtr'],z['ytr'],z['Xva'],z['yva']
# rebuild validation metadata/order by rerunning extraction (fast because traces are local)
val=[x for x in rows if x['split']=='validation']
u2,l2,used,missing=B.extract_segments(val,'/tmp/msw-teacher-traces-msw100-validation-activations/beam1/validation0',offset=-22,method='activation-center-flux',delta_mode='segment',unit_context='tri',normalize_mode='uv',feature_mode='cep-energy',unit_space='phones',pron=json.load(open(OUT+'/data/ru-mfa-pronunciation-msw100.json')))
# Xva order is units dict insertion order, which is sorted by key in extraction accumulation not row order. Rebuild item order mapping directly.
items=[]
for key,xs in u2.items():
 for it in xs:items.append((key,it))
# verify order corresponds exactly to flattened u2 iteration as collect() did
assert len(items)==len(yva)
byrow=collections.defaultdict(list)
for q,(key,it) in enumerate(items):byrow[it['row']].append((it['feature_interval'][0],key,q))
# classifier inputs are fixed segment statistics
sc=StandardScaler().fit(Xtr)
models=[]
lr=LogisticRegression(C=.1,max_iter=800,n_jobs=8).fit(sc.transform(Xtr),ytr);models.append(('logistic',lr,True))
rf=RandomForestClassifier(n_estimators=40,max_depth=24,min_samples_leaf=2,n_jobs=8,random_state=0).fit(Xtr,ytr);models.append(('rf24',rf,False))
for name,clf,use_scale in models:
 classes=list(clf.classes_);cix={c:i for i,c in enumerate(classes)}
 correct=0;total=0;meanrank=[]
 for u in used:
  rid=u['id'];segs=sorted(byrow[rid]);true=next(x['label'] for x in val if x['id']==rid);scores=[]
  # candidate lexicon from teacher-aligned validation row itself is unknown for other words; use train lexicon unit_names l2
  for lab,lex in l2.items():
   keys=[k.casefold() for k in lex['unit_names']]
   # tri keys reconstruct exactly as extraction
   keys=[(keys[i-1] if i else '<w>')+'|'+keys[i]+'|'+(keys[i+1] if i+1<len(keys) else '</w>') for i in range(len(keys))]
   if len(keys)!=len(segs):scores.append((lab,-1e9));continue
   lp=0.0;bad=False
   for pos,(_,truekey,q) in enumerate(segs):
    xx=Xva[q:q+1];xx=sc.transform(xx) if use_scale else xx
    if keys[pos] not in cix:bad=True;break
    pr=clf.predict_proba(xx)[0];lp+=np.log(max(pr[cix[keys[pos]]],1e-12))
   if not bad:scores.append((lab,lp))
  if not scores:continue
  scores.sort(key=lambda z:z[1],reverse=True);rank=[x[0] for x in scores].index(true)+1;meanrank.append(rank);correct+=scores[0][0]==true;total+=1
 print(name,'oracle-segment word acc',correct/max(1,total),'meanrank',np.mean(meanrank),'rows',total)
