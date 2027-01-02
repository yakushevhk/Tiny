# Validation-only teacher-guided Fisher/whitening transform experiment.
# Unit labels and initial segmentation come from offline teacher traces; the transform itself is explicit linear algebra.
import sys,json,numpy as np,time,pickle
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_teacher_rules as TM
import build_teacher_rules as B
from build_rule_artifacts import readwav
from build_segmental_verifier_artifact import resample
from dtw_numba import dtw_matrix,pack
B.uv_detail=TM.uv_detail_loose_energy
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
t0=time.time();rawunits,lex0=pickle.load(open('/tmp/msw100-rawunits-cache.pkl','rb'))
# Compute supervised within/between scatter for 15-d canonical unit frames.
D=15;Sw=np.zeros((D,D));Sb=np.zeros((D,D));gm=np.zeros(D);gcount=0
unitmeans=[]
for key in sorted(rawunits):
 st=np.stack([resample(z['frames']) for z in rawunits[key]]) # n,8,15
 mean=st.mean(0);unitmeans.append(mean)
 for p in range(mean.shape[0]):
  z=st[:,p,:]-mean[p];Sw+=z.T@z;gm+=mean[p];gcount+=1
gm/=gcount
for mean in unitmeans:
 for p in range(mean.shape[0]):
  z=(mean[p]-gm)[:,None];Sb+=z@z.T
# scale convention irrelevant after eig regularization
print('scatter trace',np.trace(Sw),np.trace(Sb),'sec',time.time()-t0,flush=True)
def invsqrt(A,frac):
 ev,U=np.linalg.eigh(A);order=np.argsort(ev)[::-1];ev=ev[order];U=U[:,order];ev2=np.maximum(ev,frac*ev[0]);return U@np.diag(1/np.sqrt(ev2))@U.T,ev
# build/evaluate teacher composite templates after transform
art=json.load(open('/tmp/rules-msw100-train80-teacher-compositional.json'))
validx=[i for i,x in enumerate(rows) if x['split']=='validation']
feats=[]
for i in validx:feats.append(B.with_delta(B.uv_detail(readwav(rows[i]['path']),'uv','cep-energy')[0],'cep-energy'))
templates=[{'label':x['label'],'frames':np.array(x['frames'],float)} for x in art['lexicon']]
true=[rows[i]['label'] for i in validx];outs={}
def evaltrans(W,name):
 tf=[f@W for f in feats];tt=[{'label':x['label'],'frames':x['frames']@W} for x in templates]
 X,L=pack(tf,maxlen=120);T,TL=pack([x['frames'] for x in tt],maxlen=180);Dmat=dtw_matrix(X,L,T,TL);labs=[x['label'] for x in tt]
 pred=np.argmin(Dmat,1);acc=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);top5=sum(true[i] in [labs[x] for x in np.argsort(Dmat[i])[:5]] for i in range(len(true)))/len(true)
 print(name,acc,'top5',top5,'sec',time.time()-t0,flush=True);outs[name]=(Dmat,labs,true)
evaltrans(np.eye(15),'identity')
for frac in [1.0,.1,.03,.01,.003]:
 W,ev=invsqrt(Sw,frac);evaltrans(W,'withinwhite'+str(frac))
# Fisher generalized directions: solve invsqrt(Sw) Sb invsqrt(Sw), project top k
for frac in [.03,.01]:
 Ws,ev=invsqrt(Sw,frac);M=Ws@Sb@Ws;ev2,U=np.linalg.eigh(M);order=np.argsort(ev2)[::-1];U=U[:,order]
 for k in [5,8,12,15]:
  W=(U[:,:k].T@Ws).T  # multiply frames by W gives k dims because f@W
  evaltrans(W,'fisher'+str(frac)+'k'+str(k))
# combine best with speech var-ez
try:
 zs=np.load('/tmp/msw100-speech-var-ez-validation.npz',allow_pickle=True);Ss=zs['S']
 for name,(St,labs,true2) in outs.items():
  res=[]
  for w in np.linspace(0,1,21):
   Zs=(Ss-Ss.mean(1,keepdims=True))/(Ss.std(1,keepdims=True)+1e-9);Zt=(St-St.mean(1,keepdims=True))/(St.std(1,keepdims=True)+1e-9);Z=(1-w)*Zs+w*Zt
   pred=np.argmin(Z,1);acc=sum(true2[i]==labs[j] for i,j in enumerate(pred))/len(true2);res.append((acc,w))
  print(name,'combo',sorted(res,reverse=True)[:2],flush=True)
except Exception as e:print('combo skip',e)
