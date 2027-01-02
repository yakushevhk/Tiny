# Train explicit discriminative posterior over frequent exact triphone/phase
# units with canonical phone/phase backoff for rare contexts. Research artifact.
import pickle,numpy as np,time,collections,os,json
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.decomposition import PCA
pcadim=int(os.environ.get('PCADIM','32'));alpha=float(os.environ.get('ALPHA','10'));mincnt=int(os.environ.get('MINCNT','50'))
src=os.environ.get('FRAMES','/tmp/fleurs-cw22-frames-ctx2-off22-sref-durfix.pkl')
out=os.environ.get('OUT',f'/tmp/cont-exactback-posterior-pca{pcadim}.pkl')
t0=time.time();cf=pickle.load(open(src,'rb'))['classframes']
pool=collections.defaultdict(list);ncexact=0;ncback=0
for k,X in cf.items():
 base=k.rsplit('#p',1)[0];parts=base.split('|')
 if len(parts)!=3:continue
 if len(X)>=mincnt:
  key=k;ncexact+=1
 else:
  key=parts[1].casefold()+'#p'+k.rsplit('#p',1)[1];ncback+=1
 pool[key].append(X)
names=sorted(pool);ni={k:i for i,k in enumerate(names)}
xs=[];ys=[]
for c in names:
 X=np.concatenate(pool[c],axis=0).astype(np.float32);xs.append(X);ys.append(np.full(len(X),ni[c],dtype=np.int32))
X=np.concatenate(xs,axis=0);y=np.concatenate(ys);N=len(y);K=len(names)
print('frames',N,'classes',K,'exactkeys',ncexact,'backoffkeys',ncback,'dim',X.shape[1],flush=True)
sub=np.arange(0,N,3);sc=StandardScaler().fit(X[sub]);pca=PCA(n_components=pcadim,random_state=0).fit(sc.transform(X[sub]));poly=PolynomialFeatures(degree=2,include_bias=False)
qdim=len(poly.fit_transform(pca.transform(sc.transform(X[:2])))[0])+1
cnt=np.bincount(y,minlength=K).astype(np.float64);cw=(N/(K*cnt)).astype(np.float64)**float(os.environ.get('CWEXP','0'))
print('qdim',qdim,'weights',cw.min(),cw.max(),flush=True)
xtx=np.zeros((qdim,qdim),dtype=np.float64);xty=np.zeros((qdim,K),dtype=np.float64);chunk=20000
bounds=np.r_[0,np.flatnonzero(y[1:]!=y[:-1])+1,len(y)]
for st in range(0,N,chunk):
 en=min(N,st+chunk);Q=poly.transform(pca.transform(sc.transform(X[st:en]))).astype(np.float64);Q=np.concatenate([Q,np.ones((en-st,1))],axis=1)
 yy=y[st:en];w=cw[yy];Qw=Q*w[:,None];xtx+=Q.T@Qw
 for a,b in zip(bounds,bounds[1:]):
  if b<=st or a>=en:continue
  aa=max(a,st)-st;bb=min(b,en)-st;c=int(y[st+aa]);xty[:,c]+=Qw[aa:bb].sum(0)
 if st%200000==0:print('cov',st,'sec',time.time()-t0,flush=True)
xtx.flat[::qdim+1]+=alpha;coef=np.linalg.solve(xtx,xty)
ixs=[];calcap=int(os.environ.get('CALCAP','30'))
for c in range(K):
 ix=np.where(y==c)[0]
 if len(ix)>calcap:ix=ix[np.linspace(0,len(ix)-1,calcap).round().astype(int)]
 ixs.append(ix)
ix=np.sort(np.concatenate(ixs))
# Streaming calibration: exact-context models have thousands of classes, so
# materializing all class scores at once needlessly requires multiple GiB.
ssum=np.zeros(K,dtype=np.float64);ssq=np.zeros(K,dtype=np.float64);sn=np.zeros(K,dtype=np.float64);calchunk=5000
for st in range(0,len(ix),calchunk):
 ii=ix[st:st+calchunk];Q=poly.transform(pca.transform(sc.transform(X[ii]))).astype(np.float64);Q=np.concatenate([Q,np.ones((len(ii),1))],axis=1);P=Q@coef
 yy=y[ii]
 for c in range(K):
  mask=yy==c
  if np.any(mask):
   z=P[mask,c];ssum[c]+=z.sum();ssq[c]+=(z*z).sum();sn[c]+=len(z)
mu=ssum/np.maximum(sn,1);var=ssq/np.maximum(sn,1)-mu*mu;sd=np.sqrt(np.maximum(var,1e-12))+1e-6
print('calibration frames',len(ix),'cap',calcap,'sec',time.time()-t0,flush=True)
pickle.dump({'scaler':sc,'input_pca':pca,'poly':poly,'coef':coef,'mean':mu,'std':sd,'names':names,'pcadim':pcadim,'alpha':alpha,'cwexp':float(os.environ.get('CWEXP','0')),'frames':N,'mincnt':mincnt,'exactkeys':ncexact,'provenance':'continuous exact triphone/phase keys above count threshold plus canonical phone/phase backoff'},open(out,'wb'))
print(json.dumps({'out':out,'sec':time.time()-t0,'classes':K,'frames':N,'qdim':qdim,'exactkeys':ncexact},ensure_ascii=False),flush=True)
