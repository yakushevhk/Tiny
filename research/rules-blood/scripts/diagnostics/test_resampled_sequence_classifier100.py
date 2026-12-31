# Validation-only whole-word sequence-linear diagnostic on fixed-length resampled explicit DSP sequences.
import sys,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier,LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');feats=pickle.load(open('/tmp/msw100-alltrain-speech-feats.pkl','rb'))
def res(f,n):
 if len(f)==n:return f.copy()
 pos=np.linspace(0,len(f)-1,n);lo=np.floor(pos).astype(int);hi=np.minimum(lo+1,len(f)-1);t=(pos-lo)[:,None]
 return f[lo]*(1-t)+f[hi]*t
t0=time.time();sp=np.array([x['split'] for x in rows]);y=np.array([x['label'] for x in rows])
for n in [10,20,30]:
 X=np.array([np.concatenate([res(f,n).reshape(-1),[len(f)*.02]]) for f in feats]).astype(np.float32)
 tr=sp=='train';va=sp=='validation';sc=StandardScaler().fit(X[tr]);Ltr=sc.transform(X[tr]);Lva=sc.transform(X[va])
 print('n',n,'shape',X.shape,'sec',time.time()-t0,flush=True)
 for clf,name in [(RidgeClassifier(alpha=1),'ridge'),(LogisticRegression(C=.1,max_iter=800,n_jobs=8),'logistic.1')]:
  clf.fit(Ltr,y[tr]);print(name,'train',accuracy_score(y[tr],clf.predict(Ltr)),'validation',accuracy_score(y[va],clf.predict(Lva)),flush=True)
 if n==20:
  clf=DecisionTreeClassifier(max_depth=16,min_samples_leaf=5,random_state=0).fit(Ltr,y[tr]);print('tree16','train',accuracy_score(y[tr],clf.predict(Ltr)),'validation',accuracy_score(y[va],clf.predict(Lva)),flush=True)
