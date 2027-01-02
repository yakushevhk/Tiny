import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_causal_speech_rules as C
from build_rule_artifacts import dba
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
sa=json.load(open('/tmp/rules-msw100-train80-speech-ema.json'));mean=np.array(sa['frontend_train_mean']);scales=np.array(sa['frontend_train_scales'])
def feat(row,avg=2,ew=.5,zw=.5,deriv_energy=False):
 z=C.trimmed(row);base=C.ema_transform(z,mean,scales,sa['frontend_ema_alpha'],avg)
 ee=z[:,13].astype(float);zc=z[:,14].astype(float)
 ee=(ee-ee.mean())/(ee.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
 extra=np.column_stack([ee,zc])
 n=(len(extra)//avg)*avg
 if avg>1:extra=extra[:n].reshape(n//avg,avg,2).mean(1)
 # trim/pad rare mismatch
 L=len(base);extra=extra[:L]
 if len(extra)<L:extra=np.pad(extra,((0,L-len(extra)),(0,0)),mode='edge')
 if deriv_energy:
  de=np.zeros_like(extra);de[1:]=extra[1:]-extra[:-1];extra=np.concatenate([extra,de],1)
 return np.concatenate([base,ew*extra[:,0:1],zw*extra[:,1:2]] + ([0.3*extra[:,2:]] if deriv_energy else []),axis=1)
t0=time.time();outs={}
for name,ew,zw,de in [('base',0,0,False),('ez',0.5,0.5,False),('e',0.5,0,False),('ezstrong',1,1,False),('ezd',0.5,0.5,True)]:
 feats=[feat(x,2,ew,zw,de) for x in rows]
 templates=[]
 for lab in sorted(set(x['label'] for x in rows)):
  ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab]
  templates.append({'label':lab,'frames':dba([feats[i] for i in ids],iters=4)})
 ev,labs,S=SM.evaluate(rows,feats,templates,'validation')
 acc=sum(x['correct'] for x in ev)/len(ev);top5=0
 print(name,acc,'sec',time.time()-t0,flush=True)
 outs[name]=(S,labs)
 if name=='ez':np.savez('/tmp/msw100-speech-ez-validation.npz',S=S,labs=np.array(labs),true=np.array([x['label'] for x in rows if x['split']=='validation']))
# combine ez with teacher
z=np.load('/tmp/msw100-validation-score-matrices.npz',allow_pickle=True);St=z['St'];true=[str(x) for x in z['true']]
for name,(S,labs) in outs.items():
 best=[]
 for w in np.linspace(0,1,21):
  Zs=(S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9);Zt=(St-St.mean(1,keepdims=True))/(St.std(1,keepdims=True)+1e-9);Z=(1-w)*Zs+w*Zt
  pred=np.argmin(Z,1);acc=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);best.append((acc,w))
 print(name,'combo best',sorted(best,reverse=True)[:3])
