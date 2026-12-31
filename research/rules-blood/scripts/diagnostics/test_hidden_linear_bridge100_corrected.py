# Corrected offline diagnostic: align 25 Hz teacher encoder frames to 100 Hz explicit DSP frames
# using the same output-frame->feature-frame mapping as teacher rule extraction.
# Previous frame-by-frame pairing was invalid because it ignored the 4x rate difference and trim offset.
import sys,json,numpy as np,time,os
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_teacher_rules as TM
from build_rule_artifacts import readwav
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
def loadh(splitdir,x):
 fp=f'{splitdir}/{x["id"]}.final.json';hp=f'{splitdir}/{x["id"]}-encoder_output.f32bin'
 if not os.path.exists(fp) or not os.path.exists(hp):return None,None
 return json.load(open(fp)),np.fromfile(hp,dtype=np.float32).reshape((-1,512))
def cropbounds(meta,t):
 ev=[e for e in meta.get('forced_events',[]) if not e.get('blank')]
 if ev:return max(0,min(int(e['frame']) for e in ev)-1),min(t,max(int(e['frame'])+max(1,int(e.get('duration',1))) for e in ev)+2)
 return 0,t
def collect(splitdir,rows,back=20,future=10,offset=-22.0):
 X=[];H=[]
 for x in rows:
  meta,mh=loadh(splitdir,x)
  if mh is None:continue
  base,a,btrim=TM.uv_detail_loose_energy(readwav(x['path']))[0],None,None
  base,a,btrim=TM.uv_detail_loose_energy(readwav(x['path']))
  aa,bb=cropbounds(meta,len(mh))
  # encoder output q maps to full-audio 10ms index q*4+offset; base is trimmed at a
  for q in range(aa,bb):
   c=int(round(q*4+offset-a))
   lo=c-back;hi=c+future
   if lo<0 or hi>=len(base):continue
   X.append(base[lo:hi+1].reshape(-1));H.append(mh[q])
 return np.array(X),np.array(H)
train=[x for x in rows if x['split']=='train'];va=[x for x in rows if x['split']=='validation'];t0=time.time()
for back,future in [(20,0),(20,5),(20,10),(30,10),(20,20)]:
 Xtr,Htr=collect('/tmp/msw-teacher-traces-msw100-train80-activations/beam1/train80',train,back,future)
 Xva,Hva=collect('/tmp/msw-teacher-traces-msw100-validation-activations/beam1/validation0',sorted(va,key=lambda x:x['id'])[:400],back,future)
 sc=StandardScaler().fit(Xtr);A=sc.transform(Xtr);B=sc.transform(Xva)
 print('back/future',back,future,'shapes',A.shape,B.shape,'sec',time.time()-t0,flush=True)
 for alpha in [1,10,100]:
  rg=Ridge(alpha=alpha).fit(A,Htr);P=rg.predict(B)
  cos=float(((P*Hva).sum(1)/(np.linalg.norm(P,axis=1)*np.linalg.norm(Hva,axis=1)+1e-9)).mean())
  mse=float(((P-Hva)**2).mean());var=float(((Hva-Hva.mean(0))**2).mean())
  Pt=rg.predict(A[:2000]);ct=float(((Pt*Htr[:2000]).sum(1)/(np.linalg.norm(Pt,axis=1)*np.linalg.norm(Htr[:2000],axis=1)+1e-9)).mean())
  print(' ridge',alpha,'cos',cos,'r2like',1-mse/(var+1e-9),'traincos',ct,flush=True)
