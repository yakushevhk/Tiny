# Validation-only segment-level unit classification diagnostic. Boundaries are teacher-forced;
# classifier input is only explicit DSP frames available to Pure Blood runtime.
import sys,json,pickle,numpy as np,time,collections
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
import build_msw_teacher_rules as TM
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,RidgeClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
OUT='/home/ubuntu/repos/Tiny/research/rules-blood';B.uv_detail=TM.uv_detail_loose_energy
rows=[json.loads(x) for x in open(OUT+'/data/msw-ru-100-train80-manifest.jsonl')]
units,lex=pickle.load(open('/tmp/msw100-rawunits-cache.pkl','rb'))
def feat(fr,nseg=3):
 ix=np.linspace(0,len(fr),nseg+1).astype(int);parts=[]
 for i in range(nseg):
  z=fr[ix[i]:max(ix[i+1],ix[i]+1)];parts.extend([z.mean(0),z.std(0)])
 extra=np.array([len(fr)*.01,np.log1p(len(fr)),fr[0,13],fr[-1,13],fr[:,13].mean(),fr[:,13].std()])
 return np.concatenate([fr.mean(0),fr.std(0)]+parts+[extra]).astype(np.float32)
def collect(units):
 X=[];y=[];meta=[]
 for key,xs in units.items():
  for z in xs:X.append(feat(z['frames']));y.append(key);meta.append((z['row'],z['feature_interval']))
 return np.array(X),np.array(y),meta
t0=time.time();Xtr,ytr,mtr=collect(units);print('train segments',Xtr.shape,'classes',len(set(ytr)),'sec',time.time()-t0,flush=True)
val=[x for x in rows if x['split']=='validation']
u2,l2,used,missing=B.extract_segments(val,'/tmp/msw-teacher-traces-msw100-validation-activations/beam1/validation0',offset=-22,method='activation-center-flux',delta_mode='segment',unit_context='tri',normalize_mode='uv',feature_mode='cep-energy',unit_space='phones',pron=json.load(open(OUT+'/data/ru-mfa-pronunciation-msw100.json')))
Xva,yva,mva=collect(u2);print('validation segments',Xva.shape,'classes',len(set(yva)),'sec',time.time()-t0,flush=True)
sc=StandardScaler().fit(Xtr);Ltr=sc.transform(Xtr);Lva=sc.transform(Xva)
for clf,name in [(RidgeClassifier(alpha=1),'ridge'),(LogisticRegression(C=.1,max_iter=800,n_jobs=4),'logistic.1'),(DecisionTreeClassifier(max_depth=8,min_samples_leaf=5,random_state=0),'tree8'),(DecisionTreeClassifier(max_depth=14,min_samples_leaf=5,random_state=0),'tree14')]:
 clf.fit(Ltr,ytr);pv=clf.predict(Lva);print(name,'train',accuracy_score(ytr,clf.predict(Ltr)),'val-unit',accuracy_score(yva,pv),flush=True)
 # oracle-boundary word diagnostic: correct if all units of a word are correct
 byrow=collections.defaultdict(list)
 for (rid,iv),p,t in zip(mva,pv,yva):byrow[rid].append((iv[0],p==t))
 allok=np.mean([all(z[1] for z in sorted(v)) for v in byrow.values()]);meanunit=np.mean([np.mean([z[1] for z in v]) for v in byrow.values()])
 print(name,'oracle-boundary all-units-correct rows',allok,'mean row unit acc',meanunit,flush=True)
np.savez('/tmp/msw100-unit-segment-data.npz',Xtr=Xtr,ytr=ytr,Xva=Xva,yva=yva)
