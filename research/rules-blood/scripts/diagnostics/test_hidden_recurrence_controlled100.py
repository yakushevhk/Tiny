# Controlled corrected diagnostic for explicit linear recurrent approximation of teacher hidden dynamics.
# Fixes edge-frame clamping (all rows), separates h-only copy dynamics from DSP input contribution,
# and measures free-running rollout rather than only teacher-forced one-step prediction.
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
 xs=[]
 for q in range(aa,bb):
  c=int(round(q*4+offset-a));lo=max(0,min(len(base)-1,c-2));hi=max(lo+1,min(len(base),c+3))
  z=base[lo:hi];plo=max(0,min(len(base)-1,c-8));phi=max(plo+1,min(len(base),c));past=base[plo:phi]
  xs.append(np.concatenate([z.mean(0),z.std(0),past.mean(0)]))
 return {'id':x['id'],'label':x['label'],'h':h[aa:bb].astype(np.float32),'x':np.array(xs,dtype=np.float32)}
def collect(splitdir,rr):
 out=[]
 for x in rr:
  z=loadone(splitdir,x)
  if z and len(z['h'])>2:out.append(z)
 return out
def regression_data(data,usex=True):
 X=[];Y=[]
 for z in data:
  for t in range(1,len(z['h'])):
   X.append(np.concatenate([z['h'][t-1],z['x'][t] if usex else np.zeros(45,dtype=np.float32)]));Y.append(z['h'][t])
 return np.array(X),np.array(Y)
def metrics(P,Y):
 cos=float(((P*Y).sum(1)/(np.linalg.norm(P,axis=1)*np.linalg.norm(Y,axis=1)+1e-9)).mean());mse=float(((P-Y)**2).mean());var=float(((Y-Y.mean(0))**2).mean())
 return cos,1-mse/(var+1e-9)
def statfeat(h,nseg=5):
 ix=np.linspace(0,len(h),nseg+1).astype(int);parts=[]
 for i in range(nseg):
  z=h[ix[i]:max(ix[i+1],ix[i]+1)];parts.extend([z.mean(0),z.std(0)])
 return np.concatenate([h.mean(0),h.std(0)]+parts).astype(np.float32)
def rollout(z,rg,sc,zero_x=False):
 h=np.zeros_like(z['h'])
 for t in range(len(h)):
  xx=np.zeros(45,dtype=np.float32) if zero_x else z['x'][t]
  inp=np.concatenate([h[t-1] if t else np.zeros(512,dtype=np.float32),xx])[None,:]
  h[t]=rg.predict(sc.transform(inp))[0]
 return h
t0=time.time();train=[x for x in rows if x['split']=='train'];val=[x for x in rows if x['split']=='validation']
tr=collect('/tmp/msw-teacher-traces-msw100-train80-activations/beam1/train80',train);va=collect('/tmp/msw-teacher-traces-msw100-validation-activations/beam1/validation0',val)
print('rows',len(tr),len(va),'sec',time.time()-t0,flush=True)
out={'rows':[len(tr),len(va)]}
for usex in [False,True]:
 X,Y=regression_data(tr,usex);Xv,Yv=regression_data(va,usex);sc=StandardScaler(with_mean=False).fit(X)
 print('mode usex',usex,'pairs',X.shape,'sec',time.time()-t0,flush=True)
 for alpha in [100,1000,10000]:
  rg=Ridge(alpha=alpha).fit(sc.transform(X),Y);P=rg.predict(sc.transform(Xv));cos,r2=metrics(P,Yv)
  # coefficient block scale diagnostic after fitted-input scaling
  cf=rg.coef_;an=float(np.mean(np.abs(cf[:,:512])));bn=float(np.mean(np.abs(cf[:,512:])))
  print('usex',usex,'alpha',alpha,'tf cos',cos,'r2',r2,'coefabs h/x',an,bn,'sec',time.time()-t0,flush=True)
  if usex:
   # free rollout validation only; also zero-x input ablation
   for zx in [False,True]:
    Pseq=[];Tseq=[];F=[];yy=[]
    for z in va:
     pr=rollout(z,rg,sc,zx);Pseq.append(pr);Tseq.append(z['h']);F.append(statfeat(pr));yy.append(z['label'])
    # mean cosine by frame across concatenated rollout positions
    Pcat=np.concatenate(Pseq);Tcat=np.concatenate(Tseq);rcos,r2x=metrics(Pcat,Tcat)
    # train classifier on teacher-forced train rollouts is too costly/biased; use true hidden train stats as oracle class centroids for validation-only diagnostic
    F=np.array(F);yy=np.array(yy)
    # simple nearest-centroid diagnostic trained from rollout train subset (same rules/input, no teacher hidden at runtime)
    Ft=[];yt=[]
    for z in tr[:2000]:Ft.append(statfeat(rollout(z,rg,sc,zx)));yt.append(z['label'])
    Ft=np.array(Ft);yt=np.array(yt);labs=sorted(set(yt));C=np.array([Ft[yt==w].mean(0) for w in labs]);d=((F[:,None,:]-C[None,:,:])**2).sum(2);pred=np.array(labs)[np.argmin(d,1)];acc=float(np.mean(pred==yy))
    print('usex',usex,'alpha',alpha,'rollout zero_x',zx,'cos',rcos,'r2',r2x,'centroidval',acc,'sec',time.time()-t0,flush=True)
    out[f'full_a{alpha}_zx{zx}']={'cos':rcos,'r2':r2x,'centroid_validation':acc}
json.dump(out,open('/tmp/msw100-hidden-recurrence-controlled.json','w'),indent=2)
