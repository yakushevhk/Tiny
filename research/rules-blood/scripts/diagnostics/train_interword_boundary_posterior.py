# Train an explicit binary inter-word transition scorer from offline teacher
# blank supervision. Quadratic ridge coefficients are exported directly; this is
# a deterministic rule artifact, not a neural runtime.
import pickle,numpy as np,time,os,json
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.decomposition import PCA
src=os.environ.get('SRC','/tmp/fleurs-interword-transition-frames-ctx2-off22dur.pkl')
out=os.environ.get('OUT','/tmp/interword-transition-posterior-pca32.pkl')
t0=time.time();z=pickle.load(open(src,'rb'));P=z['pos'].astype(np.float32);N=z['neg'].astype(np.float32)
n=min(len(P),len(N),int(os.environ.get('CAP','180000')))
P=P[np.linspace(0,len(P)-1,n).astype(int)];N=N[np.linspace(0,len(N)-1,n).astype(int)]
X=np.concatenate([P,N],axis=0);y=np.r_[np.ones(n),-np.ones(n)].astype(np.float64)
pcadim=int(os.environ.get('PCADIM','32'));alpha=float(os.environ.get('ALPHA','10'))
sc=StandardScaler().fit(X[::3]);pca=PCA(n_components=pcadim,random_state=0).fit(sc.transform(X[::3]));poly=PolynomialFeatures(degree=2,include_bias=False)
poly.fit(pca.transform(sc.transform(X[:2])))
Q=poly.transform(pca.transform(sc.transform(X))).astype(np.float64);Q=np.concatenate([Q,np.ones((len(Q),1))],axis=1)
A=Q.T@Q;A.flat[::A.shape[0]+1]+=alpha;b=Q.T@y;coef=np.linalg.solve(A,b)
pred=Q@coef;mu=float(pred.mean());sd=float(pred.std()+1e-6)
obj={'scaler':sc,'input_pca':pca,'poly':poly,'coef':coef.astype(np.float64),'mean':mu,'std':sd,'pcadim':pcadim,'alpha':alpha,'frames':len(X),'pos':len(P),'neg':len(N),'provenance':'explicit binary inter-word transition scorer; positive exact teacher blank events before word-initial pieces; exact TDT frame+duration intervals; offline research only'}
pickle.dump(obj,open(out,'wb'))
print(json.dumps({'out':out,'sec':time.time()-t0,'frames':len(X),'pos':len(P),'neg':len(N),'qdim':len(coef),'trainposmean':float(((pred[:n]-mu)/sd).mean()),'trainnegmean':float(((pred[n:]-mu)/sd).mean())},ensure_ascii=False),flush=True)
def score_rows(Z,model):
 X=model['scaler'].transform(Z.astype(np.float32));X=model['input_pca'].transform(X);Q=model['poly'].transform(X).astype(np.float64);Q=np.concatenate([Q,np.ones((len(Q),1))],axis=1)
 return ((Q@model['coef'])-model['mean'])/model['std']
