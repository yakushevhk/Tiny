import sys,json,numpy as np,os
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
def loadone(splitdir,x):
 p=f'{splitdir}/{x["id"]}-encoder_output.f32bin'
 if not os.path.exists(p):return None
 return np.fromfile(p,dtype=np.float32).reshape((-1,512))
def crop(h,x):
 t=len(h);ev=[e for e in x.get('forced_events',[]) if not e.get('blank')]
 if ev:
  a=max(0,min(int(e['frame']) for e in ev)-1);b=min(t,max(int(e['frame'])+max(1,int(e.get('duration',1))) for e in ev)+2)
  if b>a+2:return h[a:b]
 return h
def feat(h,nseg=5):
 if len(h)<nseg:return np.concatenate([h.mean(0),h.std(0),np.zeros(512*nseg*2,dtype=np.float32)])
 ix=np.linspace(0,len(h),nseg+1).astype(int);parts=[]
 for i in range(nseg):
  z=h[ix[i]:max(ix[i+1],ix[i]+1)];parts.extend([z.mean(0),z.std(0)])
 return np.concatenate([h.mean(0),h.std(0)]+parts).astype(np.float32)
def load(splitdir,rows):
 X=[];y=[];ids=[]
 for x in rows:
  fp=f'{splitdir}/{x["id"]}.final.json'
  if not os.path.exists(fp):continue
  h=loadone(splitdir,x)
  if h is None:continue
  X.append(feat(crop(h,json.load(open(fp)))));y.append(x['label']);ids.append(x['id'])
 return np.array(X),np.array(y),ids
train=[x for x in rows if x['split']=='train'];val=[x for x in rows if x['split']=='validation'];byid={x['id']:x for x in rows}
Xtr,ytr,_=load('/tmp/msw-teacher-traces-msw100-train80-activations/beam1/train80',train);Xva,yva,vids=load('/tmp/msw-teacher-traces-msw100-validation-activations/beam1/validation0',val)
sc=StandardScaler().fit(Xtr);clf=RidgeClassifier(alpha=1).fit(sc.transform(Xtr),ytr);pv=clf.predict(sc.transform(Xva))
durs=np.array([byid[z]['duration'] for z in vids])
print('overall',np.mean(pv==yva),'n',len(pv))
for lo,hi in [(0,.18),(.18,.25),(.25,.35),(.35,2)]:
 m=(durs>=lo)&(durs<hi);print('bin',lo,hi,'n',int(m.sum()),'acc',float(np.mean(pv[m]==yva[m])))
