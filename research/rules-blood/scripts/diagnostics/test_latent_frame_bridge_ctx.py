# Offline diagnostic: frame-level bridge from non-neural DSP context windows to teacher encoder latent clusters.
# This measures feasibility; it is not runtime code.
import glob,json,numpy as np,time,random
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
import sys
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from msc_features import frames_from_pcm,cmvn,CEP
from build_rule_artifacts import readwav
t0=time.time();files=sorted(glob.glob('/tmp/msw-teacher-traces-msw100-train80-activations/beam1/train80/*-encoder_output.f32bin'))
random.Random(0).shuffle(files);trainf=files[:300];valf=files[300:400]
def collect(fs,offset=-22,ctx=2,maxper=4000):
 X=[];H=[];meta=[]
 for p in fs:
  fin=p.replace('-encoder_output.f32bin','.final.json');x=json.load(open(fin));T=x['encoder_frames'];enc=np.fromfile(p,dtype='<f4').reshape(T,512)
  wav=x['wav'];f15=frames_from_pcm(readwav(wav));cep=cmvn(f15)[:,:CEP];cep=cep/(cep.std(0)+1e-6)
  # normalized energy/zcr append
  ee=f15[:,CEP].astype(float);zc=f15[:,CEP+1].astype(float);ee=(ee-ee.mean())/(ee.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6);base=np.concatenate([cep,ee[:,None],zc[:,None]],1)
  for e in x['forced_events']:
   if e.get('blank'):continue
   fr=int(e['frame'])
   for rel in [-3,-2,-1,0]:
    ei=fr+rel
    if ei<0 or ei>=T:continue
    q=ei*4+offset
    if q-ctx<0 or q+ctx>=len(base):continue
    xx=base[q-ctx:q+ctx+1].reshape(-1)
    X.append(xx);H.append(enc[ei]);meta.append((x['id'],ei,e['piece']))
    if len(X)>=maxper:return np.array(X),np.array(H),meta
 return np.array(X),np.array(H),meta
for offset,ctx in [(-22,2),(-22,5),(-22,10),(-14,5),(0,5)]:
 Xtr,Htr,mtr=collect(trainf,offset=offset,ctx=ctx);Xva,Hva,mva=collect(valf,offset=offset,ctx=ctx)
 print('offset',offset,'ctx',ctx,'shapes',Xtr.shape,Xva.shape,'sec',time.time()-t0,flush=True)
 for k in [32,64]:
  km=KMeans(k,random_state=0,n_init=5).fit(Htr);ytr=km.predict(Htr);yva=km.predict(Hva)
  majority=max(np.bincount(ytr))/len(ytr)
  for depth in [6,10,16]:
   clf=DecisionTreeClassifier(max_depth=depth,min_samples_leaf=4,random_state=0).fit(Xtr,ytr);pred=clf.predict(Xva);acc=accuracy_score(yva,pred);tra=accuracy_score(ytr,clf.predict(Xtr))
   print(' k',k,'tree',depth,'val',acc,'train',tra,'majority',majority,flush=True)
  lr=LogisticRegression(max_iter=300,C=.5).fit(Xtr,ytr);print(' k',k,'linear val',accuracy_score(yva,lr.predict(Xva)),'train',accuracy_score(ytr,lr.predict(Xtr)),flush=True)
