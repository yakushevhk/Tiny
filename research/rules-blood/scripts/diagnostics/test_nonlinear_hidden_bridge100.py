# Offline nonlinear bridge ceiling diagnostic: compress teacher hidden frames to PCA32, then compare
# explicit linear ridge vs nonlinear MLP regression from waveform-only DSP context.
# MLP is a research ceiling only, not an allowed runtime component.
import sys,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge,RidgeClassifier,LogisticRegression
from sklearn.neural_network import MLPRegressor
# reuse exact alignment helpers by executing module import (it unfortunately runs work if imported, so copy needed source)
import importlib.util
spec=importlib.util.spec_from_file_location('PH','/tmp/test_pseudo_hidden_dsp100.py')
# cannot import without running; duplicate minimal by exec-up-to marker is unsafe, so use saved original logic through runpy only once? Instead reuse cached arrays if present is impossible.
# Compactly reimplement loader below.
import json,os
import build_msw_teacher_rules as TM
from build_rule_artifacts import readwav
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
def loadh(splitdir,x):
 fp=f'{splitdir}/{x["id"]}.final.json';hp=f'{splitdir}/{x["id"]}-encoder_output.f32bin'
 if not os.path.exists(fp) or not os.path.exists(hp):return None,None
 return json.load(open(fp)),np.fromfile(hp,dtype=np.float32).reshape((-1,512))
def cropbounds(meta,t):
 ev=[e for e in meta.get('forced_events',[]) if not e.get('blank')]
 if ev:return max(0,min(int(e['frame']) for e in ev)-1),min(t,max(int(e['frame'])+max(1,int(e.get('duration',1))) for e in ev)+2)
 return 0,t
def aligned(row,splitdir,ctx=10):
 meta,H=loadh(splitdir,row)
 if H is None:return None
 base=TM.uv_detail_loose_energy(readwav(row['path']))[0];t=min(len(H),len(base));a,b=cropbounds(meta,t);a=max(a,ctx);b=min(b,t-ctx)
 if b<=a:return None
 X=[];hh=[]
 for q in range(a,b):X.append(base[q-ctx:q+ctx+1].reshape(-1));hh.append(H[q])
 return np.array(X),np.array(hh),a,b,len(base)
def collect(rr,splitdir,ctx=10):
 X=[];H=[];per={}
 for r in rr:
  z=aligned(r,splitdir,ctx)
  if z is None:continue
  x,h,a,b,n=z;X.append(x);H.append(h);per[r['id']]=(a,b,n)
 return np.concatenate(X),np.concatenate(H),per
def statfeat(H,nseg=5):
 ix=np.linspace(0,len(H),nseg+1).astype(int);parts=[]
 for i in range(nseg):
  z=H[ix[i]:max(ix[i+1],ix[i]+1)];parts.extend([z.mean(0),z.std(0)])
 return np.concatenate([H.mean(0),H.std(0)]+parts).astype(np.float32)
t0=time.time();ctx=10;train=[x for x in rows if x['split']=='train'];val=[x for x in rows if x['split']=='validation']
Xtr,Htr,pertr=collect(train,'/tmp/msw-teacher-traces-msw100-train80-activations/beam1/train80',ctx);print('aligned',Xtr.shape,'sec',time.time()-t0,flush=True)
hs=StandardScaler().fit(Htr);Ztr=hs.transform(Htr);pca=PCA(n_components=32,random_state=0).fit(Ztr);Ptr=pca.transform(Ztr);print('pca var',pca.explained_variance_ratio_.sum(),flush=True)
xs=StandardScaler().fit(Xtr);Ltr=xs.transform(Xtr)
models=[]
lr=Ridge(alpha=10).fit(Ltr,Ptr);models.append(('linear-ridge',lr))
mlp=MLPRegressor(hidden_layer_sizes=(128,),alpha=1.0,max_iter=100,random_state=0).fit(Ltr,Ptr);models.append(('mlp128-ceiling',mlp))
print('fit sec',time.time()-t0,flush=True)
def evalreg(model):
 tr=model.predict(Ltr);print(type(model).__name__,'traincos',np.mean(np.sum(tr*Ptr,1)/(np.linalg.norm(tr,axis=1)*np.linalg.norm(Ptr,axis=1)+1e-9)),flush=True)
 return model
for n,m in models:evalreg(m)
# Build sequence statistics for true/predicted PCA hidden and classify words.
def pseudorow(row,splitdir,model):
 z=aligned(row,splitdir,ctx)
 if z is None:return None
 x,h,a,b,n=z;P=model.predict(xs.transform(x)).astype(np.float32);T=pca.transform(hs.transform(h)).astype(np.float32)
 return statfeat(P),statfeat(T)
ytr=[];yva=[];store={n:([],[]) for n,m in models};trueh=([],[])
for split,rr,sd in [("train",train,"/tmp/msw-teacher-traces-msw100-train80-activations/beam1/train80"),("validation",val,"/tmp/msw-teacher-traces-msw100-validation-activations/beam1/validation0")]:
 for r in rr:
  z0=pseudorow(r,sd,models[0][1])
  if z0 is None:continue
  yy=r["label"]
  if split=="train":ytr.append(yy)
  else:yva.append(yy)
  slot=0 if split=="train" else 1
  store[models[0][0]][slot].append(z0[0]);trueh[slot].append(z0[1])
  for n,m in models[1:]:
   z=pseudorow(r,sd,m)
   if z is not None:store[n][slot].append(z[0])
ytr=np.array(ytr);yva=np.array(yva)
for n in list(store)+['truehidden-pca32']:
 A=np.array(store[n][0]) if n in store else np.array(trueh[0]);B=np.array(store[n][1]) if n in store else np.array(trueh[1])
 ss=StandardScaler().fit(A);clf=LogisticRegression(C=.1,max_iter=500,n_jobs=4).fit(ss.transform(A),ytr)
 print(n,'word validation',np.mean(clf.predict(ss.transform(B))==yva),'train',np.mean(clf.predict(ss.transform(A))==ytr),'sec',time.time()-t0,flush=True)
