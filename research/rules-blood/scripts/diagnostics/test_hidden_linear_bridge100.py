# Offline diagnostic: linear predictability of teacher encoder hidden vectors from explicit DSP context.
# Research boundary measurement only; not a proposed production runtime by itself.
import glob,json,numpy as np,time,sys,os,random
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from msc_features import frames_from_pcm,cmvn,CEP
from build_rule_artifacts import readwav
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
t0=time.time()
def rowids(split):
 return [x['id'] for x in [json.loads(z) for z in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')] if x['split']==split]
def collect(trace_dir,ids,ctx=5,offset=-22,maxrows=None,maxper=100000):
 X=[];H=[]
 for ri,rid in enumerate(ids[:maxrows]):
  fp=f'{trace_dir}/{rid}.final.json';hp=f'{trace_dir}/{rid}-encoder_output.f32bin'
  if not os.path.exists(fp) or not os.path.exists(hp):continue
  x=json.load(open(fp));T=x['encoder_frames'];enc=np.fromfile(hp,dtype='<f4').reshape(T,512)
  f15=frames_from_pcm(readwav(x['wav']));cep=cmvn(f15)[:,:CEP];cep=cep/(cep.std(0)+1e-6)
  ee=f15[:,CEP].astype(float);zc=f15[:,CEP+1].astype(float);ee=(ee-ee.mean())/(ee.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6);base=np.concatenate([cep,ee[:,None],zc[:,None]],1)
  for ei in range(T):
   q=ei*4+offset
   if q-ctx<0 or q+ctx>=len(base):continue
   X.append(base[q-ctx:q+ctx+1].reshape(-1));H.append(enc[ei])
   if len(X)>=maxper:break
  if len(X)>=maxper:break
 return np.array(X),np.array(H)
tr=rowids('train');va=rowids('validation')
# use deterministic hash order, not speaker-overlapping random sampling; validation is speaker-disjoint.
tr=sorted(tr)[:1200]
for ctx in [2,5,10]:
 Xtr,Htr=collect('/tmp/msw-teacher-traces-msw100-train80-activations/beam1/train80',tr,ctx=ctx,maxper=40000)
 Xva,Hva=collect('/tmp/msw-teacher-traces-msw100-validation-activations/beam1/validation0',sorted(va)[:400],ctx=ctx,maxper=20000)
 print('ctx',ctx,'shapes',Xtr.shape,Xva.shape,'sec',time.time()-t0,flush=True)
 sc=StandardScaler().fit(Xtr);A=sc.transform(Xtr);B=sc.transform(Xva)
 for alpha in [.1,1,10,100]:
  rg=Ridge(alpha=alpha).fit(A,Htr);P=rg.predict(B)
  # cosine and fraction variance explained per frame, plus class-centroid diagnostic
  cos=float(((P*Hva).sum(1)/(np.linalg.norm(P,axis=1)*np.linalg.norm(Hva,axis=1)+1e-9)).mean())
  mse=float(((P-Hva)**2).mean());var=float((Hva**2).mean())
  print(' ridge',alpha,'cos',cos,'r2like',1-mse/var,'traincos',float((((rg.predict(A[:2000]))*Htr[:2000]).sum(1)/(np.linalg.norm(rg.predict(A[:2000]),axis=1)*np.linalg.norm(Htr[:2000],axis=1)+1e-9)).mean()),flush=True)
