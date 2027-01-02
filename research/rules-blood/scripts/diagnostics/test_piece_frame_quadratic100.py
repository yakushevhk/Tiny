# Direct teacher-symbolic frame bridge diagnostic: explicit polynomial DSP→BPE-piece frame scores.
# This tests the required waveform/DSP→symbolic state bridge directly rather than reconstructing hidden vectors.
import sys,json,numpy as np,time,os
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_teacher_rules as TM
from build_rule_artifacts import readwav
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
def loadone(splitdir,x,offset=-22.0,past=10,future=10):
 fp=f'{splitdir}/{x["id"]}.final.json'
 if not os.path.exists(fp):return None
 meta=json.load(open(fp));ev=meta.get('forced_events',[])
 base,a,btrim=TM.uv_detail_loose_energy(readwav(x['path']));pad=np.pad(base,((past,future),(0,0)),mode='edge');X=[];Y=[];QS=[]
 for e in ev:
  if e.get('blank'):continue
  st=int(e['frame']);en=st+max(1,int(e.get('duration',1)))
  for q in range(st,en):
   c=int(round(q*4+offset-a));cc=max(0,min(len(base)-1,c))+past
   X.append(pad[cc-past:cc+future+1].reshape(-1));Y.append(e['piece']);QS.append(q)
 if len(X)<2:return None
 return {'label':x['label'],'X':np.array(X),'Y':np.array(Y),'q':np.array(QS)}
def collect(rr,sd):
 out=[]
 for x in rr:
  z=loadone(sd,x)
  if z is not None:out.append(z)
 return out
t0=time.time();train=[x for x in rows if x['split']=='train'];val=[x for x in rows if x['split']=='validation'];tr=collect(train,'/tmp/msw-teacher-traces-msw100-train80-activations/beam1/train80');va=collect(val,'/tmp/msw-teacher-traces-msw100-validation-activations/beam1/validation0')
Xtr=np.concatenate([z['X'] for z in tr]);ytr=np.concatenate([z['Y'] for z in tr]);Xva=np.concatenate([z['X'] for z in va]);yva=np.concatenate([z['Y'] for z in va]);pieces=sorted(set(ytr));pidx={p:i for i,p in enumerate(pieces)};Ytr=np.eye(len(pieces),dtype=np.float32)[[pidx[x] for x in ytr]];yvi=np.array([pidx.get(x,-1) for x in yva])
xs=StandardScaler().fit(Xtr);xp=PCA(n_components=32,random_state=0).fit(xs.transform(Xtr));Ztr=xp.transform(xs.transform(Xtr));Zva=xp.transform(xs.transform(Xva));poly=PolynomialFeatures(degree=2,include_bias=False)
print('rows',len(tr),len(va),'frames',Xtr.shape,Xva.shape,'pieces',len(pieces),'sec',time.time()-t0,flush=True)
models=[]
models.append(('linear-pca32',Ridge(alpha=10).fit(Ztr,Ytr),False))
Qtr=poly.fit_transform(Ztr);Qva=poly.transform(Zva)
for alpha in [1,10,100]:models.append((f'quadratic-pca32-a{alpha}',Ridge(alpha=alpha).fit(Qtr,Ytr),True))
for name,m,quad in models:
 Sva=m.predict(Qva if quad else Zva);pred=np.argmax(Sva,1);valid=yvi>=0;acc=np.mean(pred[valid]==yvi[valid])
 # row statistic: fraction of correct token frames and all-token-correct rate
 rowfrac=[];allok=[]
 pos=0
 for z in va:
  n=len(z['Y']);pp=pred[pos:pos+n];yy=yvi[pos:pos+n];pos+=n;rowfrac.append(np.mean(pp==yy));allok.append(np.all(pp==yy))
 print(name,'frame acc',acc,'mean row frac',np.mean(rowfrac),'all-token rows',np.mean(allok),'sec',time.time()-t0,flush=True)
# Oracle sanity: distributions and shortest classes
counts={p:sum(ytr==p) for p in pieces};print('piece count quantiles',np.quantile(list(counts.values()),[0,.5,1]),'minpieces',sorted(counts.items(),key=lambda x:x[1])[:8],flush=True)
