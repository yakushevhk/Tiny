# Validation-only diagnostic: how much word-class information is present in fixed explicit DSP segment statistics?
# This is a ceiling/bridge measurement, not yet a production rule artifact.
import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_teacher_rules as TM
from build_rule_artifacts import readwav
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,RidgeClassifier
from sklearn.tree import DecisionTreeClassifier
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl')
def feat(x,nseg=5):
 base=TM.uv_detail_loose_energy(readwav(x['path']))[0]
 ix=np.linspace(0,len(base),nseg+1).astype(int);parts=[]
 for i in range(nseg):
  z=base[ix[i]:max(ix[i+1],ix[i]+1)];parts.extend([z.mean(0),z.std(0)])
 # append duration and simple onset/offset energy shape
 ee=base[:,13]
 extra=np.array([len(base)*.01,ee[:max(1,len(ee)//5)].mean(),ee[-max(1,len(ee)//5):].mean(),ee.mean(),ee.std()])
 return np.concatenate([base.mean(0),base.std(0)]+parts+[extra]).astype(np.float32)
t0=time.time();X=[];y=[];sp=[]
for x in rows:X.append(feat(x));y.append(x['label']);sp.append(x['split'])
X=np.array(X);y=np.array(y);sp=np.array(sp);print('features',X.shape,'sec',time.time()-t0,flush=True)
tr=sp=='train';va=sp=='validation';sc=StandardScaler().fit(X[tr]);Ltr=sc.transform(X[tr]);Lva=sc.transform(X[va])
for clf,name in [(RidgeClassifier(alpha=1.0),'ridge'),(LogisticRegression(C=.1,max_iter=1000,n_jobs=4),'logistic.1'),(LogisticRegression(C=1,max_iter=1000,n_jobs=4),'logistic1'),(DecisionTreeClassifier(max_depth=10,min_samples_leaf=5,random_state=0),'tree10'),(DecisionTreeClassifier(max_depth=16,min_samples_leaf=5,random_state=0),'tree16')]:
 clf.fit(Ltr,y[tr]);print(name,'train',np.mean(clf.predict(Ltr)==y[tr]),'validation',np.mean(clf.predict(Lva)==y[va]),flush=True)
np.savez('/tmp/msw100-fixed-dsp-features.npz',X=X,y=y,sp=sp)
