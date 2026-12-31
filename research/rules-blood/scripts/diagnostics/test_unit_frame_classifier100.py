# Validation-only diagnostic: teacher-aligned frame/frame-context classification of explicit phone-group units.
# This measures whether sparse explicit discriminative rules can form the DSP->symbolic-state bridge.
import sys,json,pickle,numpy as np,time,collections
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
import build_msw_teacher_rules as TM
from build_rule_artifacts import readwav
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
OUT='/home/ubuntu/repos/Tiny/research/rules-blood';B.uv_detail=TM.uv_detail_loose_energy
rows=[json.loads(x) for x in open(OUT+'/data/msw-ru-100-train80-manifest.jsonl')]
units,lex=pickle.load(open('/tmp/msw100-rawunits-cache.pkl','rb'))
t0=time.time()
def rowsegs_from_units(units):
 d=collections.defaultdict(list)
 for key,xs in units.items():
  for z in xs:d[z['row']].append((key,z['feature_interval'][0],z['feature_interval'][1]))
 return {k:sorted(v,key=lambda z:z[1]) for k,v in d.items()}
def base_for(row):return TM.uv_detail_loose_energy(readwav(row['path']))[0]
def collect(rows,rowsegs,ctx=5,maxrows=None):
 X=[];y=[];met=[];byid={x['id']:x for x in rows};nr=0
 for rid,segs in sorted(rowsegs.items()):
  if rid not in byid:continue
  base=base_for(byid[rid]);nr+=1
  for key,a,b in segs:
   for t in range(a,b):
    if t-ctx<0 or t+ctx>=len(base):continue
    X.append(base[t-ctx:t+ctx+1].reshape(-1));y.append(key);met.append((rid,key,t,a,b))
  if maxrows and nr>=maxrows:break
 return np.array(X),np.array(y),met
train=[x for x in rows if x['split']=='train'];val=[x for x in rows if x['split']=='validation']
trsegs=rowsegs_from_units(units)
Xtr,ytr,mtr=collect(train,trsegs,ctx=5)
print('train frames',Xtr.shape,'classes',len(set(ytr)),'sec',time.time()-t0,flush=True)
# Extract validation symbolic intervals offline with the same teacher forced alignment method.
u2,l2,used,missing=B.extract_segments(val,'/tmp/msw-teacher-traces-msw100-validation-activations/beam1/validation0',offset=-22,method='activation-center-flux',delta_mode='segment',unit_context='tri',normalize_mode='uv',feature_mode='cep-energy',unit_space='phones',pron=json.load(open(OUT+'/data/ru-mfa-pronunciation-msw100.json')))
vasegs={u['id']:u['segments'] for u in used}
Xva,yva,mva=collect(val,vasegs,ctx=5)
print('validation frames',Xva.shape,'classes',len(set(yva)),'usedrows',len(used),'missing',len(missing),'sec',time.time()-t0,flush=True)
# keep only validation frames whose class exists in train
trainset=set(ytr);mask=np.array([z in trainset for z in yva]);Xva2,yva2,mva2=Xva[mask],yva[mask],[z for z,m in zip(mva,mask) if m]
print('covered validation',len(yva2),'of',len(yva),'majority',max(np.bincount(np.searchsorted(np.array(sorted(set(ytr))),ytr)))/len(ytr),flush=True)
# cap training frames per class for tractable exact-tree diagnostics; validation remains complete
trng=collections.defaultdict(list)
for i,z in enumerate(ytr):trng[z].append(i)
keep=np.array(sorted(i for z,ix in trng.items() for i in ix[:500]))
XtrFit,ytrFit=Xtr[keep],ytr[keep]
print('tree train capped',XtrFit.shape,flush=True)
for depth in [8,12,16,20]:
 clf=DecisionTreeClassifier(max_depth=depth,min_samples_leaf=3,random_state=0).fit(XtrFit,ytrFit)
 pv=clf.predict(Xva2);print('tree',depth,'train',accuracy_score(ytrFit,clf.predict(XtrFit)),'frame-val',accuracy_score(yva2,pv),'leaves',clf.get_n_leaves(),flush=True)
 # segment-level vote diagnostic
 segg=collections.defaultdict(list);segy={}
 for (rid,key,t,a,b),p,tt in zip(mva2,pv,yva2):segg[(rid,key,a,b)].append(p);segy[(rid,key,a,b)]=tt
 ok=0
 for k,ps in segg.items():ok+=collections.Counter(ps).most_common(1)[0][0]==segy[k]
 print(' tree',depth,'segment-vote',ok/max(1,len(segg)),'segments',len(segg),flush=True)
sc=StandardScaler().fit(Xtr);Ltr=sc.transform(Xtr);Lva=sc.transform(Xva2)
for C in [.03,.1,.3]:
 clf=LogisticRegression(C=C,max_iter=600,n_jobs=4).fit(Ltr,ytr)
 pv=clf.predict(Lva);print('logistic',C,'train',accuracy_score(ytr,clf.predict(Ltr)),'frame-val',accuracy_score(yva2,pv),flush=True)
np.savez('/tmp/msw100-unit-frame-data.npz',Xtr=Xtr,ytr=ytr,Xva=Xva2,yva=yva2)
