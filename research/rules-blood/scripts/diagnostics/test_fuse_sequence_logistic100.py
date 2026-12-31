# Validation-only ensemble diagnostic: fuse elastic DTW template costs with fixed-length explicit linear sequence scores.
import sys,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');feats=pickle.load(open('/tmp/msw100-alltrain-speech-feats.pkl','rb'))
def res(f,n):
 pos=np.linspace(0,len(f)-1,n);lo=np.floor(pos).astype(int);hi=np.minimum(lo+1,len(f)-1);t=(pos-lo)[:,None]
 return f[lo]*(1-t)+f[hi]*t
sp=np.array([x['split'] for x in rows]);y=np.array([x['label'] for x in rows]);n=20
X=np.array([np.concatenate([res(f,n).reshape(-1),[len(f)*.02]]) for f in feats]).astype(np.float32)
tr=np.where(sp=='train')[0];va=np.where(sp=='validation')[0];sc=StandardScaler().fit(X[tr])
clf=LogisticRegression(C=.1,max_iter=800,n_jobs=8).fit(sc.transform(X[tr]),y[tr])
Dv=clf.decision_function(sc.transform(X[va]));classes=list(clf.classes_);true=[rows[i]['label'] for i in va]
print('linear alone',np.mean(np.array(classes)[np.argmax(Dv,1)]==np.array(true)),flush=True)
# alltrain k1 speech DTW matrix and train80 teacher variance matrix
zs=np.load('/tmp/msw100-alltrain-k1-validation.npz',allow_pickle=True);Ss=zs['S'];labs=[str(x) for x in zs['labs']]
zt=np.load('/tmp/msw100-teacher-var-validation.npz',allow_pickle=True);St=zt['S']
def zrow(A):return (A-A.mean(1,keepdims=True))/(A.std(1,keepdims=True)+1e-9)
def ordermap(A,names):return np.array([[names.index(x) for x in row] for row in A])
# classifier cost in label order: negative decision score, row-z normalized
ix=[classes.index(x) for x in labs];Lc=-Dv[:,ix]
Zs=zrow(Ss);Zt=zrow(St);Zl=zrow(Lc)
best=[]
for ws in [0,.4,.5,.6,.7,.8,1.0]:
 for wt in [0,.1,.2,.3,.4,.5]:
  wl=1-ws-wt
  if wl<-.001:continue
  Z=ws*zrow(Ss)+wt*zrow(St)+wl*zrow(Lc);pred=np.argmin(Z,1);acc=np.mean([labs[j]==true[i] for i,j in enumerate(pred)]);best.append((acc,ws,wt,wl))
print('fusion best')
for z in sorted(best,reverse=True)[:12]:print(z,flush=True)
np.savez('/tmp/msw100-sequence-linear-validation-scores.npz',L=Lc,labs=np.array(labs),true=np.array(true),D=Dv,classes=np.array(classes))
