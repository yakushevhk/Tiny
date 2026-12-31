# Cache alltrain alignment centers plus full explicit DSP trajectories for fast hidden-bridge context sweeps.
import sys,json,numpy as np,os,pickle,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_teacher_rules as TM
from build_rule_artifacts import readwav
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl')
def loadone(splitdir,x,offset=-22.0):
 fp=f'{splitdir}/{x["id"]}.final.json';hp=f'{splitdir}/{x["id"]}-encoder_output.f32bin'
 if not os.path.exists(fp) or not os.path.exists(hp):return None
 meta=json.load(open(fp));H=np.fromfile(hp,dtype=np.float32).reshape((-1,512));ev=[e for e in meta.get('forced_events',[]) if not e.get('blank')]
 aa=max(0,min(int(e['frame']) for e in ev)-1) if ev else 0;bb=min(len(H),max(int(e['frame'])+max(1,int(e.get('duration',1))) for e in ev)+2) if ev else len(H)
 base,a,btrim=TM.uv_detail_loose_energy(readwav(x['path']));cs=[]
 for q in range(aa,bb):cs.append(int(round(q*4+offset-a)))
 if not cs:return None
 return {'label':x['label'],'base':base.astype(np.float32),'centers':np.array(cs,dtype=np.int16),'H':np.array(H[aa:bb],dtype=np.float32)}
def collect(rr,sd):
 out=[]
 for x in rr:
  z=loadone(sd,x)
  if z is not None:out.append(z)
 return out
t=time.time();train=[x for x in rows if x['split']=='train'];val=[x for x in rows if x['split']=='validation'];tr=collect(train,'/tmp/msw-teacher-traces-msw100-alltrain-activations/beam1/train0');va=collect(val,'/tmp/msw-teacher-traces-msw100-validation-activations/beam1/validation0')
pickle.dump((tr,va),open('/tmp/msw100-alltrain-hidden-center-cache.pkl','wb'))
print('cached rows',len(tr),len(va),'sec',time.time()-t,'bytes',os.path.getsize('/tmp/msw100-alltrain-hidden-center-cache.pkl'),flush=True)
