# Fast validation-only sweep of encoder-output/DSP timestamp alignment for the hidden bridge.
import sys,json,numpy as np,time,os
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_teacher_rules as TM
from build_rule_artifacts import readwav
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
def prep(splitdir,rr):
 out=[]
 for x in rr:
  fp=f'{splitdir}/{x["id"]}.final.json';hp=f'{splitdir}/{x["id"]}-encoder_output.f32bin'
  if not os.path.exists(fp) or not os.path.exists(hp):continue
  meta=json.load(open(fp));h=np.fromfile(hp,dtype=np.float32).reshape((-1,512));base,a,b=TM.uv_detail_loose_energy(readwav(x['path']))
  ev=[e for e in meta.get('forced_events',[]) if not e.get('blank')]
  aa=max(0,min(int(e['frame']) for e in ev)-1) if ev else 0;bb=min(len(h),max(int(e['frame'])+max(1,int(e.get('duration',1))) for e in ev)+2) if ev else len(h)
  out.append((base,a,h,aa,bb))
 return out
def collect(data,offset,back=20,future=10):
 X=[];H=[]
 for base,a,h,aa,bb in data:
  for q in range(aa,bb):
   c=int(round(q*4+offset-a));lo=c-back;hi=c+future
   if lo>=0 and hi<len(base):X.append(base[lo:hi+1].reshape(-1));H.append(h[q])
 return np.array(X),np.array(H)
t0=time.time();train=[x for x in rows if x['split']=='train'][:3000];va=[x for x in rows if x['split']=='validation'][:250]
tr=prep('/tmp/msw-teacher-traces-msw100-train80-activations/beam1/train80',train);vd=prep('/tmp/msw-teacher-traces-msw100-validation-activations/beam1/validation0',va);print('loaded',len(tr),len(vd),'sec',time.time()-t0,flush=True)
for off in [-70,-60,-50,-40,-30,-20]:
 Xtr,Htr=collect(tr,off);Xva,Hva=collect(vd,off);sc=StandardScaler().fit(Xtr);rg=Ridge(alpha=10).fit(sc.transform(Xtr),Htr);P=rg.predict(sc.transform(Xva))
 cos=float(((P*Hva).sum(1)/(np.linalg.norm(P,axis=1)*np.linalg.norm(Hva,axis=1)+1e-9)).mean());mse=float(((P-Hva)**2).mean());var=float(((Hva-Hva.mean(0))**2).mean())
 print('offset',off,'n',len(Xtr),len(Xva),'cos',cos,'r2like',1-mse/(var+1e-9),'sec',time.time()-t0,flush=True)
