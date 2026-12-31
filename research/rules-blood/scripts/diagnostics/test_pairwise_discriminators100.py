# Validation diagnostic for explicit pairwise linear discriminators on frequent morphological confusions.
# These are interpretable fixed linear rules, not hidden neural inference; integration would require train-only pair selection.
import sys,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');feats=pickle.load(open('/tmp/msw100-alltrain-speech-feats.pkl','rb'))
def res(f,n=20):
 pos=np.linspace(0,len(f)-1,n);lo=np.floor(pos).astype(int);hi=np.minimum(lo+1,len(f)-1);t=(pos-lo)[:,None];return f[lo]*(1-t)+f[hi]*t
sp=np.array([x['split'] for x in rows]);y=np.array([x['label'] for x in rows]);X=np.array([np.concatenate([res(f).reshape(-1),[len(f)*.02]]) for f in feats]).astype(np.float32)
pairs=[('который','которые'),('эти','этим'),('они','мне'),('был','было'),('эта','это'),('была','было'),('все','всем'),('что','чтобы'),('том','тем'),('эту','этого')]
for a,b in pairs:
 tr=(sp=='train')&((y==a)|(y==b));va=(sp=='validation')&((y==a)|(y==b))
 if not tr.sum() or not va.sum():continue
 yy=(y[tr]==b).astype(int);yv=(y[va]==b).astype(int);clf=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500)).fit(X[tr],yy)
 pv=clf.predict(X[va]);acc=np.mean(pv==yv);ptr=clf.predict(X[tr]);print(a,b,'trainbin',np.mean(ptr==yy),'valbin',acc,'nval',len(yv),'coef_nonzero',np.mean(clf.named_steps['logisticregression'].coef_!=0),flush=True)
