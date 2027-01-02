# Offline diagnostic: can an explicit linear recurrence approximate causal teacher hidden dynamics?
# This tests a waveform/DSP -> latent-state bridge hypothesis that local context regression cannot capture.
import sys,json,numpy as np,time,os,pickle
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_teacher_rules as TM
from build_rule_artifacts import readwav
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,RidgeClassifier
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
def loadone(splitdir,x,offset=-22.0):
 fp=f'{splitdir}/{x["id"]}.final.json';hp=f'{splitdir}/{x["id"]}-encoder_output.f32bin'
 if not os.path.exists(fp) or not os.path.exists(hp):return None
 meta=json.load(open(fp));h=np.fromfile(hp,dtype=np.float32).reshape((-1,512))
 ev=[e for e in meta.get('forced_events',[]) if not e.get('blank')]
 aa=max(0,min(int(e['frame']) for e in ev)-1) if ev else 0;bb=min(len(h),max(int(e['frame'])+max(1,int(e.get('duration',1))) for e in ev)+2) if ev else len(h)
 base,a,btrim=TM.uv_detail_loose_energy(readwav(x['path']))
 xs=[];valid=[]
 for q in range(aa,bb):
  c=int(round(q*4+offset-a));lo=max(0,c-2);hi=min(len(base),c+3)
  if hi-lo<2:valid.append(False);continue
  z=base[lo:hi]
  # local explicit DSP: mean/std over the 20-40 ms corresponding to one encoder frame plus a longer past average
  past=base[max(0,c-8):max(1,c)]
  xs.append(np.concatenate([z.mean(0),z.std(0),past.mean(0)]));valid.append(True)
 return {'id':x['id'],'label':x['label'],'h':h[aa:bb],'x':np.array(xs,dtype=np.float32),'valid':np.array(valid)}
def collect(splitdir,rr):
 out=[]
 for x in rr:
  z=loadone(splitdir,x)
  if z and len(z['h'])==len(z['x']) and len(z['h'])>2:out.append(z)
 return out
def regression_data(data):
 X=[];Y=[]
 for z in data:
  for t in range(1,len(z['h'])):
   X.append(np.concatenate([z['h'][t-1],z['x'][t]]));Y.append(z['h'][t])
 return np.array(X),np.array(Y)
def statfeat(h,nseg=5):
 ix=np.linspace(0,len(h),nseg+1).astype(int);parts=[]
 for i in range(nseg):
  z=h[ix[i]:max(ix[i+1],ix[i]+1)];parts.extend([z.mean(0),z.std(0)])
 return np.concatenate([h.mean(0),h.std(0)]+parts).astype(np.float32)
def rollout(z,A,B):
 h=np.zeros_like(z['h'])
 for t in range(len(h)):
  inp=np.concatenate([h[t-1] if t else np.zeros(512,dtype=np.float32),z['x'][t]])
  h[t]=inp@np.concatenate([A,B],0)
 return h
t0=time.time();train=[x for x in rows if x['split']=='train'];val=[x for x in rows if x['split']=='validation']
tr=collect('/tmp/msw-teacher-traces-msw100-train80-activations/beam1/train80',train);va=collect('/tmp/msw-teacher-traces-msw100-validation-activations/beam1/validation0',val)
print('rows',len(tr),len(va),'sec',time.time()-t0,flush=True)
X,Y=regression_data(tr);print('pairs',X.shape,Y.shape,'sec',time.time()-t0,flush=True)
sc=StandardScaler(with_mean=False).fit(X)
for alpha in [1,100]:
 rg=Ridge(alpha=alpha).fit(sc.transform(X),Y);print('fit',alpha,'sec',time.time()-t0,flush=True)
 W=rg.coef_.T # input x hidden; includes inverse scaling is wrong if using scaled input; use prediction function directly for teacher forced
 # teacher-forced validation one-step
 Xv,Yv=regression_data(va);P=rg.predict(sc.transform(Xv));cos=float(((P*Yv).sum(1)/(np.linalg.norm(P,axis=1)*np.linalg.norm(Yv,axis=1)+1e-9)).mean());mse=float(((P-Yv)**2).mean());var=float(((Yv-Yv.mean(0))**2).mean())
 print('alpha',alpha,'teacher-forced cos',cos,'r2like',1-mse/(var+1e-9),'sec',time.time()-t0,flush=True)
 # rollout through the learned scikit model using scaled inputs
 def roll(z):
  h=np.zeros_like(z['h'])
  for t in range(len(h)):
   inp=np.concatenate([h[t-1] if t else np.zeros(512,dtype=np.float32),z['x'][t]])[None,:]
   h[t]=rg.predict(sc.transform(inp))[0]
  return h
 Ftr=[];Fva=[];ytr=[];yva=[]
 # cap train rows for speed/memory but preserve class balance ordering
 for z in tr:Ftr.append(statfeat(roll(z)));ytr.append(z['label'])
 for z in va:Fva.append(statfeat(roll(z)));yva.append(z['label'])
 Ftr=np.array(Ftr);Fva=np.array(Fva);ytr=np.array(ytr);yva=np.array(yva)
 ss=StandardScaler().fit(Ftr);clf=RidgeClassifier(alpha=1).fit(ss.transform(Ftr),ytr)
 print('alpha',alpha,'rollout-stat ridge train',np.mean(clf.predict(ss.transform(Ftr))==ytr),'validation',np.mean(clf.predict(ss.transform(Fva))==yva),'sec',time.time()-t0,flush=True)
 pickle.dump({'coef':rg.coef_,'intercept':rg.intercept_,'scale':sc.scale_},open(f'/tmp/msw100-hidden-linear-recurrence-a{alpha}.pkl','wb'))
