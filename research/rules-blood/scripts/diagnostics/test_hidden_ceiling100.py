# Offline diagnostic: does the teacher encoder representation contain enough class information
# for the 100-word speaker-disjoint task? This is not a runtime rule and is never used in production.
import sys,json,glob,numpy as np,os,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,RidgeClassifier
from sklearn.tree import DecisionTreeClassifier
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
# train activation traces correspond exactly to train80 rows; validation activation traces use same row IDs/order.
def loadone(dir,x):
 p=f'{dir}/{x["id"]}-encoder_output.f32bin'
 if not os.path.exists(p):return None
 a=np.fromfile(p,dtype=np.float32);return a.reshape((-1,512))
def crop(h,x):
 t=len(h);ev=[e for e in x.get('forced_events',[]) if not e.get('blank')]
 if ev:
  a=max(0,min(int(e['frame']) for e in ev)-1);b=min(t,max(int(e['frame'])+max(1,int(e.get('duration',1))) for e in ev)+2)
  if b>a+2:return h[a:b]
 return h
def feat(h,nseg=5):
 # fixed explicit segment means/stds over teacher-forced token span; diagnostic only
 if len(h)<nseg:return np.concatenate([h.mean(0),h.std(0),np.zeros(512*nseg*2,dtype=np.float32)])
 ix=np.linspace(0,len(h),nseg+1).astype(int);parts=[]
 for i in range(nseg):
  z=h[ix[i]:max(ix[i+1],ix[i]+1)];parts.extend([z.mean(0),z.std(0)])
 return np.concatenate([h.mean(0),h.std(0)]+parts).astype(np.float32)
def load(splitdir,rows,tag):
 X=[];y=[];ids=[];missing=0
 for x in rows:
  fp=f'{splitdir}/{x["id"]}.final.json'
  if not os.path.exists(fp):missing+=1;continue
  meta=json.load(open(fp));h=loadone(splitdir,x)
  if h is None:missing+=1;continue
  X.append(feat(crop(h,meta)));y.append(x['label']);ids.append(x['id'])
 print(tag,'loaded',len(X),'missing',missing,flush=True)
 return np.array(X),np.array(y),ids
t0=time.time();train=[x for x in rows if x['split']=='train'];val=[x for x in rows if x['split']=='validation']
Xtr,ytr,_=load('/tmp/msw-teacher-traces-msw100-train80-activations/beam1/train80',train,'train')
Xva,yva,_=load('/tmp/msw-teacher-traces-msw100-validation-activations/beam1/validation0',val,'validation')
print('shapes',Xtr.shape,Xva.shape,'sec',time.time()-t0,flush=True)
# nearest centroid cosine/euclidean diagnostics
labs=sorted(set(ytr));C=np.array([Xtr[ytr==w].mean(0) for w in labs])
for norm in [False,True]:
 A=Xtr/np.linalg.norm(Xtr,axis=1,keepdims=True) if norm else Xtr;B=Xva/np.linalg.norm(Xva,axis=1,keepdims=True) if norm else Xva;Cc=C/np.linalg.norm(C,axis=1,keepdims=True) if norm else C
 def nearest(X):
  d=(X*X).sum(1)[:,None]+(Cc*Cc).sum(1)[None,:]-2*X@Cc.T;return np.array(labs)[np.argmin(d,1)]
 ptr=nearest(A);pva=nearest(B)
 print('centroid norm',norm,'train',np.mean(ptr==ytr),'validation',np.mean(pva==yva),flush=True)
sc=StandardScaler().fit(Xtr);Ltr=sc.transform(Xtr);Lva=sc.transform(Xva)
for clf,name in [(RidgeClassifier(alpha=1.0),'ridge'),(LogisticRegression(C=.1,max_iter=1000,n_jobs=4),'logistic.1'),(DecisionTreeClassifier(max_depth=8,min_samples_leaf=5,random_state=0),'tree8')]:
 clf.fit(Ltr,ytr);print(name,'train',np.mean(clf.predict(Ltr)==ytr),'validation',np.mean(clf.predict(Lva)==yva),flush=True)
np.savez('/tmp/msw100-hidden-diagnostic.npz',Xtr=Xtr,ytr=ytr,Xva=Xva,yva=yva)
