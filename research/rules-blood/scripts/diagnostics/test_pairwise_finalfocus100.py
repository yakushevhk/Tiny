# Final-focused pairwise linear rules: compare whole-sequence vs suffix-only explicit features.
import sys,pickle,numpy as np
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');feats=pickle.load(open('/tmp/msw100-alltrain-speech-feats.pkl','rb'))
def res(f,n=20):
 pos=np.linspace(0,len(f)-1,n);lo=np.floor(pos).astype(int);hi=np.minimum(lo+1,len(f)-1);t=(pos-lo)[:,None];return f[lo]*(1-t)+f[hi]*t
def suffix(f,frac):
 a=max(1,int(len(f)*(1-frac)));return f[a:]
sp=np.array([x['split'] for x in rows]);y=np.array([x['label'] for x in rows])
pairs=[('который','которые'),('эти','этим'),('они','мне'),('был','было'),('эта','это'),('была','было'),('все','всем'),('что','чтобы'),('том','тем'),('эту','этого')]
for mode,frac,n in [('whole',1.0,20),('suffix40',.4,8),('suffix60',.6,12),('lasthalf+len',.5,10)]:
 X=np.array([np.concatenate([res(suffix(f,frac),n).reshape(-1),[len(f)*.02]]) for f in feats]).astype(np.float32)
 vals=[];trs=[]
 for a,b in pairs:
  tr=(sp=='train')&((y==a)|(y==b));va=(sp=='validation')&((y==a)|(y==b));yy=(y[tr]==b).astype(int);yv=(y[va]==b).astype(int)
  clf=make_pipeline(StandardScaler(),LogisticRegression(C=.001,max_iter=500)).fit(X[tr],yy);vals.append(np.mean(clf.predict(X[va])==yv));trs.append(np.mean(clf.predict(X[tr])==yy))
 print(mode,'meanval',np.mean(vals),'vals',np.round(vals,3).tolist(),'meantrain',np.mean(trs),flush=True)
