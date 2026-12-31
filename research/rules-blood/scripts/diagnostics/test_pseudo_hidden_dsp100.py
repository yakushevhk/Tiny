# Offline diagnostic: does linearly predicted pseudo-hidden teacher space improve explicit DSP word classification?
# Input remains waveform-only DSP context; teacher hidden vectors are used only to fit/evaluate the research bridge.
import sys,json,numpy as np,time,os
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_teacher_rules as TM
from build_rule_artifacts import readwav
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,RidgeClassifier,LogisticRegression
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl');byid={x['id']:x for x in rows}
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
def collect(rows,splitdir,ctx):
 X=[];H=[];per={}
 for r in rows:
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
Xtr,Htr,pertr=collect(train,'/tmp/msw-teacher-traces-msw100-train80-activations/beam1/train80',ctx);print('aligned train',Xtr.shape,'sec',time.time()-t0,flush=True)
sc=StandardScaler().fit(Xtr);rg=Ridge(alpha=10).fit(sc.transform(Xtr),Htr);print('ridge fit sec',time.time()-t0,flush=True)
def pseudorow(row,splitdir):
 z=aligned(row,splitdir,ctx)
 if z is None:return None
 x,h,a,b,n=z;P=rg.predict(sc.transform(x)).astype(np.float32)
 return statfeat(P),statfeat(h)
Ftr=[];ytr=[];Ftrue=[];Fva=[];yva=[];Fvat=[]
for r in train:
 z=pseudorow(r,'/tmp/msw-teacher-traces-msw100-train80-activations/beam1/train80')
 if z:Ftr.append(z[0]);Ftrue.append(z[1]);ytr.append(r['label'])
for r in val:
 z=pseudorow(r,'/tmp/msw-teacher-traces-msw100-validation-activations/beam1/validation0')
 if z:Fva.append(z[0]);Fvat.append(z[1]);yva.append(r['label'])
Ftr=np.array(Ftr);Ftrue=np.array(Ftrue);Fva=np.array(Fva);Fvat=np.array(Fvat);ytr=np.array(ytr);yva=np.array(yva)
print('stat shapes',Ftr.shape,Fva.shape,'sec',time.time()-t0,flush=True)
for tag,A,B in [('pseudo',Ftr,Fva),('truehidden-oracle',Ftrue,Fvat)]:
 ss=StandardScaler().fit(A);Ltr=ss.transform(A);Lva=ss.transform(B)
 for clf,name in [(RidgeClassifier(alpha=1),'ridge'),(LogisticRegression(C=.1,max_iter=600,n_jobs=4),'logistic.1')]:
  clf.fit(Ltr,ytr);print(tag,name,'train',np.mean(clf.predict(Ltr)==ytr),'validation',np.mean(clf.predict(Lva)==yva),flush=True)
np.savez('/tmp/msw100-pseudo-hidden-stats.npz',Ftr=Ftr,Fva=Fva,ytr=ytr,yva=yva)
