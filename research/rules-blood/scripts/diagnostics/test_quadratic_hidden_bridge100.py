# Corrected direct hidden-bridge diagnostic: map each 25 Hz teacher hidden frame to the corresponding
# 100 Hz DSP input position using output_frame*4+offset-trim. Previous direct-context experiments without
# this conversion are superseded. MLP is an offline research ceiling, not runtime.
import sys,json,numpy as np,time,os
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_teacher_rules as TM
from build_rule_artifacts import readwav
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.neural_network import MLPRegressor
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
def loadone(splitdir,x,offset=-22.0,ctx=10):
 fp=f'{splitdir}/{x["id"]}.final.json';hp=f'{splitdir}/{x["id"]}-encoder_output.f32bin'
 if not os.path.exists(fp) or not os.path.exists(hp):return None
 meta=json.load(open(fp));H=np.fromfile(hp,dtype=np.float32).reshape((-1,512));ev=[e for e in meta.get('forced_events',[]) if not e.get('blank')]
 aa=max(0,min(int(e['frame']) for e in ev)-1) if ev else 0;bb=min(len(H),max(int(e['frame'])+max(1,int(e.get('duration',1))) for e in ev)+2) if ev else len(H)
 base,a,btrim=TM.uv_detail_loose_energy(readwav(x['path']))
 X=[];hh=[];valid=[]
 for q in range(aa,bb):
  c=int(round(q*4+offset-a))
  if c-ctx<0 or c+ctx+1>len(base):continue
  X.append(base[c-ctx:c+ctx+1].reshape(-1));hh.append(H[q]);valid.append(q-aa)
 if not X:return None
 return {'id':x['id'],'label':x['label'],'H':H[aa:bb],'Hvalid':np.array(hh),'X':np.array(X),'valid':np.array(valid)}
def collect(rr,sd):
 out=[]
 for x in rr:
  z=loadone(sd,x)
  if z is not None and len(z['X'])>2:out.append(z)
 return out
def statfeat(H,nseg=5):
 ix=np.linspace(0,len(H),nseg+1).astype(int);parts=[]
 for i in range(nseg):
  z=H[ix[i]:max(ix[i+1],ix[i]+1)];parts.extend([z.mean(0),z.std(0)])
 return np.concatenate([H.mean(0),H.std(0)]+parts).astype(np.float32)
t0=time.time();train=[x for x in rows if x['split']=='train'];val=[x for x in rows if x['split']=='validation'];tr=collect(train,'/tmp/msw-teacher-traces-msw100-train80-activations/beam1/train80');va=collect(val,'/tmp/msw-teacher-traces-msw100-validation-activations/beam1/validation0')
print('rows',len(tr),len(va),'sec',time.time()-t0,flush=True)
Xtr=np.concatenate([z['X'] for z in tr]);Htr=np.concatenate([z['Hvalid'] for z in tr]);Xva=np.concatenate([z['X'] for z in va]);Hva=np.concatenate([z['Hvalid'] for z in va])
hs=StandardScaler().fit(Htr);Ztr=hs.transform(Htr);pca=PCA(n_components=32,random_state=0).fit(Ztr);Ptr=pca.transform(Ztr);Pva=pca.transform(hs.transform(Hva));xs=StandardScaler().fit(Xtr);Ltr=xs.transform(Xtr);Lva=xs.transform(Xva)
print('frames',Xtr.shape,Xva.shape,'pcavar',pca.explained_variance_ratio_.sum(),'sec',time.time()-t0,flush=True)

from sklearn.preprocessing import PolynomialFeatures
# Explicit algebraic nonlinear bridge candidate: PCA32(input) + all degree-2 monomials.
# Every runtime operation would be a finite documented multiply/add rule; no neural layer.
xpca=PCA(n_components=32,random_state=0).fit(Ltr)
Zxtr=xpca.transform(Ltr);Zxva=xpca.transform(Lva)
models=[('linear-ridge',Ridge(alpha=10).fit(Ltr,Ptr))]
for alpha in [1,10,100]:
 poly=PolynomialFeatures(degree=2,include_bias=False);Qtr=poly.fit_transform(Zxtr);Qva=poly.transform(Zxva)
 models.append((f'quadratic-pca32-a{alpha}',Ridge(alpha=alpha).fit(Qtr,Ptr)))
 print('fit quadratic alpha',alpha,'shape',Qtr.shape,'sec',time.time()-t0,flush=True)
for name,m in models:
 if name.startswith('quadratic'):
  pred=m.predict(Qva)
 else:pred=m.predict(Lva)
 cos=np.mean(np.sum(pred*Pva,1)/(np.linalg.norm(pred,axis=1)*np.linalg.norm(Pva,axis=1)+1e-9));print(name,'validation frame cos',cos,'sec',time.time()-t0,flush=True)
def predseq(z,m,quadratic):
 xx=xs.transform(z['X']);P=(m.predict(poly.transform(xpca.transform(xx))) if quadratic else m.predict(xx)).astype(np.float32)
 return statfeat(P)
ytr=np.array([z['label'] for z in tr]);yva=np.array([z['label'] for z in va]);trueA=[];trueB=[]
for z in tr:trueA.append(statfeat(pca.transform(hs.transform(z['Hvalid'])).astype(np.float32)))
for z in va:trueB.append(statfeat(pca.transform(hs.transform(z['Hvalid'])).astype(np.float32)))
trueA=np.array(trueA);trueB=np.array(trueB)
# retain the last polynomial object; alphas differ only regression coefficients, same expansion
for name,m in models+ [('truehidden-pca32-oracle',None)]:
 if m is None:A,B=trueA,trueB
 else:
  quad=name.startswith('quadratic');A=np.array([predseq(z,m,quad) for z in tr]);B=np.array([predseq(z,m,quad) for z in va])
 ss=StandardScaler().fit(A);clf=LogisticRegression(C=.1,max_iter=500,n_jobs=4).fit(ss.transform(A),ytr)
 print(name,'word validation',np.mean(clf.predict(ss.transform(B))==yva),'train',np.mean(clf.predict(ss.transform(A))==ytr),'sec',time.time()-t0,flush=True)
