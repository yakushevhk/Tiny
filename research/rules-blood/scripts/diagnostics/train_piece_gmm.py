import os,pickle,time,numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
t0=time.time()
framesfile=os.environ.get('FRAMES','/tmp/fleurs-piecephase-frames-ctx2-off22-exactdur-notrim-snorm.pkl')
out=os.environ.get('OUT','/tmp/piece-gmm-pca64.pkl')
pcadim=int(os.environ.get('PCADIM','64'));K=int(os.environ.get('MIX','3'))
obj=pickle.load(open(framesfile,'rb'));cf=obj['classframes']
def canon(k):
 core=k.split('#p')[0]
 piece=core.split('|')[1] if '|' in core else core
 import re;m=re.search(r'#p(\d+)$',k)
 return piece+('#p'+m.group(1) if m else '')
# aggregate contexts per canonical class, optional phase mode
phase=os.environ.get('PHASE','1')!='0'
pool={}
for k,X in cf.items():
 c=canon(k)
 if not phase:c=c.split('#p')[0]
 pool.setdefault(c,[]).append(X)
# filler
if os.environ.get('FILLER',''):
 fo=pickle.load(open(os.environ['FILLER'],'rb'))
 pool['<filler>']=[fo['low'].astype(np.float32)]
names=sorted(pool);print('classes',len(names),flush=True)
X=np.concatenate([np.concatenate(pool[c],axis=0) for c in names]).astype(np.float32)
sub=np.arange(0,len(X),3);sc=StandardScaler().fit(X[sub]);pca=PCA(n_components=pcadim,random_state=0).fit(sc.transform(X[sub]))
print('fit transforms sec',round(time.time()-t0,1),flush=True)
del X
classes={}
floor=float(os.environ.get('VARFLOOR','0.05'))
for c in names:
 Xc=np.concatenate(pool[c],axis=0).astype(np.float32)
 Z=pca.transform(sc.transform(Xc)).astype(np.float32)
 n=len(Z);k=min(K,max(1,n//60))
 if k>1:
  km=KMeans(n_clusters=k,n_init=4,random_state=0).fit(Z)
  centers=km.cluster_centers_.astype(np.float32);lab=km.labels_
 else:
  centers=Z.mean(0,keepdims=True).astype(np.float32);lab=np.zeros(n,dtype=int)
 vars_=np.zeros_like(centers);logw=np.zeros(k,dtype=np.float32)
 for j in range(k):
  jj=Z[lab==j]
  if len(jj)<5:jj=Z
  vars_[j]=jj.var(0)+floor
  logw[j]=np.log(max(len(Z[lab==j]),1)/n)
 classes[c]={'centers':centers,'vars':vars_,'logw':logw,'n':n}
 print(c,len(Z),k,flush=True) if len(classes)%200==0 else None
pickle.dump({'scaler':sc,'input_pca':pca,'classes':classes,'names':names,'pcadim':pcadim,'provenance':'diagonal mixture gaussian emissions on continuous piece frames'},open(out,'wb'))
print('done',out,'sec',round(time.time()-t0,1),flush=True)
