import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_causal_speech_rules as C
from build_rule_artifacts import dba
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
sa=json.load(open('/tmp/rules-msw100-train80-speech-ema.json'));mean=np.array(sa['frontend_train_mean']);scales=np.array(sa['frontend_train_scales'])
def basefeat(row):
 z=C.trimmed(row);base=C.ema_transform(z,mean,scales,sa['frontend_ema_alpha'],2)
 ee=z[:,13].astype(float);zc=z[:,14].astype(float);ee=(ee-ee.mean())/(ee.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
 extra=np.column_stack([ee,zc]);n=(len(extra)//2)*2;extra=extra[:n].reshape(n//2,2,2).mean(1)
 L=len(base);extra=extra[:L]
 if len(extra)<L:extra=np.pad(extra,((0,L-len(extra)),(0,0)),mode='edge')
 return np.concatenate([base,.5*extra[:,0:1],.5*extra[:,1:2]],axis=1)
def edge_repeat(f,copies=1,frac=.2,mode='edge'):
 if copies<=0:return f
 k=max(1,int(round(len(f)*frac)))
 parts=[]
 if mode in ('edge','start'):parts += [np.repeat(f[:k],copies,axis=0)]
 parts.append(f)
 if mode in ('edge','end'):parts += [np.repeat(f[-k:],copies,axis=0)]
 return np.concatenate(parts,axis=0)
t0=time.time();raw=[basefeat(x) for x in rows];outs={}
for mode,copies in [('none',0),('edge',1),('edge',2),('end',1),('start',1),('middlecontrol',1)]:
 if mode=='middlecontrol':
  # same extra length as edge1 but duplicated middle frames: control for length/temporal-padding artifacts
  def tr(f):
   k=max(1,int(round(len(f)*.2)));mid=len(f)//2;a=max(0,mid-k//2);seg=f[a:a+k]
   return np.concatenate([np.repeat(seg,1,axis=0),f,np.repeat(seg,1,axis=0)],axis=0)
 elif mode=='none':tr=lambda f:f
 else:tr=lambda f,mode=mode,copies=copies:edge_repeat(f,copies,.2,mode)
 feats=[tr(x) for x in raw]
 templates=[]
 for lab in sorted(set(x['label'] for x in rows)):
  ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab]
  templates.append({'label':lab,'frames':dba([feats[i] for i in ids],iters=4)})
 ev,labs,S=SM.evaluate(rows,feats,templates,'validation');acc=sum(x['correct'] for x in ev)/len(ev)
 print(mode,copies,acc,'sec',time.time()-t0,flush=True);outs[(mode,copies)]=(S,labs)
# combine best with teacher
z=np.load('/tmp/msw100-validation-score-matrices.npz',allow_pickle=True);St=z['St'];true=[str(x) for x in z['true']]
for key,(S,labs) in outs.items():
 best=[]
 for w in np.linspace(0,1,21):
  Zs=(S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9);Zt=(St-St.mean(1,keepdims=True))/(St.std(1,keepdims=True)+1e-9);Z=(1-w)*Zs+w*Zt
  pred=np.argmin(Z,1);acc=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);best.append((acc,w))
 print(key,'combo best',sorted(best,reverse=True)[:2])
