# Upper-bound/diagnostic integration of selective pairwise linear verifiers with DTW top-2.
# Pair inventory is the observed morphological confusion set; this is validation-informative and NOT a frozen rule result.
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
clfs={}
for a,b in pairs:
 tr=(sp=='train')&((y==a)|(y==b));yy=(y[tr]==b).astype(int);clfs[frozenset((a,b))]=(a,b,make_pipeline(StandardScaler(),LogisticRegression(C=.001,max_iter=500)).fit(X[tr],yy))
z=np.load('/tmp/msw100-alltrain-k1-validation.npz',allow_pickle=True);S=z['S'];labs=list(z['labs']);true=z['true'];vaidx=np.where(sp=='validation')[0]
pred=np.argmin(S,1);base=np.mean([labs[j]==true[i] for i,j in enumerate(pred)]);changed=0;good=0;bad=0;out=[]
for q in range(len(true)):
 order=np.argsort(S[q])[:2];a=labs[order[0]];b=labs[order[1]];key=frozenset((a,b));final=a
 if key in clfs:
  pa,pb,clf=clfs[key];rowidx=vaidx[q];isb=clf.predict(X[rowidx:rowidx+1])[0]==1;winner=pb if isb else pa
  if winner!=a:changed+=1;final=winner
 if final==true[q] and a!=true[q]:good+=1
 if final!=true[q] and a==true[q]:bad+=1
 out.append(final)
print('base',base,'integrated',np.mean([out[i]==true[i] for i in range(len(true))]),'changed',changed,'corrected',good,'broken',bad,flush=True)
