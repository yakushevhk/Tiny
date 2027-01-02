# Regularization sweep for explicit pairwise linear discriminators; train-only fitting, validation-only diagnostic.
import sys,pickle,numpy as np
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
for Creg in [.0001,.001,.01,.1,1.0]:
 vals=[];trains=[]
 for a,b in pairs:
  tr=(sp=='train')&((y==a)|(y==b));va=(sp=='validation')&((y==a)|(y==b));yy=(y[tr]==b).astype(int);yv=(y[va]==b).astype(int)
  clf=make_pipeline(StandardScaler(),LogisticRegression(C=Creg,max_iter=500)).fit(X[tr],yy);vals.append(np.mean(clf.predict(X[va])==yv));trains.append(np.mean(clf.predict(X[tr])==yy))
 print('C',Creg,'valpairs',list(zip(['/'.join(x) for x in pairs],np.round(vals,3))),'meanval',np.mean(vals),'meantrain',np.mean(trains),flush=True)
