# Train an explicit discriminative canonical-phone posterior from continuous
# cross-word supervised frames. Research artifact only; coefficients are exported
# as explicit arrays, not a neural runtime.
import pickle,numpy as np,time,collections,os,json
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.decomposition import PCA
pcadim=int(os.environ.get('PCADIM','32'));alpha=float(os.environ.get('ALPHA','10'))
src=os.environ.get('FRAMES','/tmp/fleurs-cw22-frames-ctx2-off14-sref.pkl')
out=os.environ.get('OUT',f'/tmp/cont-phone-posterior-pca{pcadim}.pkl')
t0=time.time();cf=pickle.load(open(src,'rb'))['classframes']
pool=collections.defaultdict(list)
for k,X in cf.items():
 base=k.rsplit('#p',1)[0];parts=base.split('|')
 if len(parts)!=3:continue
 key=parts[1].casefold()
 if os.environ.get('PHASE',''):
  key=key+'#p'+k.rsplit('#p',1)[1]
 pool[key].append(X)
fillerX=None
if os.environ.get('FILLER',''):
 fillerobj=pickle.load(open(os.environ.get('FILLER'),'rb'))
 fillerX=(fillerobj['low'] if isinstance(fillerobj,dict) and 'low' in fillerobj else fillerobj).astype(np.float32)
 if fillerX.shape[1]==195:
  keep=[]
  for b in range(4,9):keep.extend(range(b*15,(b+1)*15))
  fillerX=fillerX[:,keep]
 if fillerX.shape[1]!=75:raise ValueError(('filler dim',fillerX.shape))
 pool['<filler>']=[fillerX]
 if isinstance(fillerobj,dict) and 'high' in fillerobj and os.environ.get('FILLERHIGH','1')!='0':
  pool['<filler_high>']=[fillerobj['high'].astype(np.float32)]
names=sorted(pool);ni={k:i for i,k in enumerate(names)}
xs=[];ys=[]
for c in names:
 X=np.concatenate(pool[c],axis=0).astype(np.float32)
 xs.append(X);ys.append(np.full(len(X),ni[c],dtype=np.int32))
X=np.concatenate(xs,axis=0);y=np.concatenate(ys);N=len(y);K=len(names)
print('frames',N,'classes',K,'dim',X.shape[1],flush=True)
sub=np.arange(0,N,3);sc=StandardScaler().fit(X[sub]);pca=PCA(n_components=pcadim,random_state=0).fit(sc.transform(X[sub]));poly=PolynomialFeatures(degree=2,include_bias=False)
qdim=len(poly.fit_transform(pca.transform(sc.transform(X[:2])))[0])+1
cnt=np.bincount(y,minlength=K).astype(np.float64);cw=(N/(K*cnt)).astype(np.float64)**float(os.environ.get("CWEXP","1"))
print('qdim',qdim,'weights',cw.min(),cw.max(),flush=True)
xtx=np.zeros((qdim,qdim),dtype=np.float64);xty=np.zeros((qdim,K),dtype=np.float64);chunk=20000
# class-grouped input: aggregate each contiguous class segment inside each chunk
bounds=np.r_[0,np.flatnonzero(y[1:]!=y[:-1])+1,len(y)]
for st in range(0,N,chunk):
 en=min(N,st+chunk);Q=poly.transform(pca.transform(sc.transform(X[st:en]))).astype(np.float64);Q=np.concatenate([Q,np.ones((en-st,1))],axis=1)
 # weighted covariance
 yy=y[st:en];w=cw[yy];Qw=Q*w[:,None];xtx+=Q.T@Qw
 for a,b in zip(bounds,bounds[1:]):
  if b<=st or a>=en:continue
  aa=max(a,st)-st;bb=min(b,en)-st;c=int(y[st+aa]);xty[:,c]+=Qw[aa:bb].sum(0)
 if st%200000==0:print('cov',st,'sec',time.time()-t0,flush=True)
np.savez_compressed(os.environ.get('COVOUT','/tmp/posterior-cov.npz'),xtx=xtx,xty=xty,names=np.array(names))
xtx.flat[::qdim+1]+=alpha;coef=np.linalg.solve(xtx,xty)
# calibration on up to 1000 deterministic frames per class
ixs=[]
for c in range(K):
 ix=np.where(y==c)[0]
 if len(ix)>1000:ix=ix[np.linspace(0,len(ix)-1,1000).round().astype(int)]
 ixs.append(ix)
ix=np.sort(np.concatenate(ixs));psum=np.zeros(K,dtype=np.float64);psq=np.zeros(K,dtype=np.float64);pn=0
for st in range(0,len(ix),20000):
 ii=ix[st:st+20000];Q=poly.transform(pca.transform(sc.transform(X[ii]))).astype(np.float64);Q=np.concatenate([Q,np.ones((len(ii),1))],axis=1);P=Q@coef
 psum+=P.sum(0);psq+=(P*P).sum(0);pn+=len(P)
mu=psum/max(1,pn);var=psq/max(1,pn)-mu*mu;sd=np.sqrt(np.maximum(var,1e-12))+1e-6
pickle.dump({'scaler':sc,'input_pca':pca,'poly':poly,'coef':coef,'mean':mu,'std':sd,'names':names,'pcadim':pcadim,'alpha':alpha,'cwexp':float(os.environ.get('CWEXP','1')),'frames':N,'provenance':'continuous cw22 ctx2 off14 sref frames, canonical phones or canonical phone/phase states aggregated across exact triphone contexts'},open(out,'wb'))
print(json.dumps({'out':out,'sec':time.time()-t0,'classes':K,'frames':N,'qdim':qdim},ensure_ascii=False),flush=True)
