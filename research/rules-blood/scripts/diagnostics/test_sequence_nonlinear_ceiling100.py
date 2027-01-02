# Offline ceiling diagnostic only: measure whether nonlinear sequence classifiers can extract more
# information from the same explicit DSP representation. These models are NOT runtime rules.
import sys,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');feats=pickle.load(open('/tmp/msw100-alltrain-speech-feats.pkl','rb'))
def res(f,n=20):
 pos=np.linspace(0,len(f)-1,n);lo=np.floor(pos).astype(int);hi=np.minimum(lo+1,len(f)-1);t=(pos-lo)[:,None]
 return f[lo]*(1-t)+f[hi]*t
sp=np.array([x['split'] for x in rows]);y=np.array([x['label'] for x in rows]);X=np.array([np.concatenate([res(f).reshape(-1),[len(f)*.02]]) for f in feats]).astype(np.float32)
tr=sp=='train';va=sp=='validation';sc=StandardScaler().fit(X[tr]);Ltr=sc.transform(X[tr]);Lva=sc.transform(X[va])
print('data',X.shape,'train',tr.sum(),'val',va.sum(),flush=True)
t=time.time()
for clf,name in [
 (MLPClassifier(hidden_layer_sizes=(128,),alpha=1.0,max_iter=120,random_state=0,early_stopping=False),'mlp128a1'),
 (MLPClassifier(hidden_layer_sizes=(64,32),alpha=1.0,max_iter=120,random_state=0,early_stopping=False),'mlp64x32a1'),
 (RandomForestClassifier(n_estimators=120,max_depth=None,min_samples_leaf=2,n_jobs=8,random_state=0),'rf120'),
 (HistGradientBoostingClassifier(max_iter=160,max_depth=8,learning_rate=.1,random_state=0),'hgb160d8')]:
 clf.fit(Ltr,y[tr]);print(name,'train',accuracy_score(y[tr],clf.predict(Ltr)),'validation',accuracy_score(y[va],clf.predict(Lva)),'sec',time.time()-t,flush=True)
