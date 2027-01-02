# Validation-only comparison: endpoint UV normalization with energy/ZCR + variance weighting.
# UV is not causal frame-by-frame, but can be used for final recognition after a causal endpoint;
# this experiment measures whether the accuracy gain justifies that split architecture.
import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_causal_speech_rules as C
from build_rule_artifacts import dba,dtw_path
from msc_features import frames_from_pcm,cmvn,CEP
from build_rule_artifacts import readwav
import importlib.util
spec=importlib.util.spec_from_file_location('HB','/home/ubuntu/repos/Tiny/research/rules-blood/scripts/build_hybrid_msw100_variance_rules.py');HB=importlib.util.module_from_spec(spec);spec.loader.exec_module(HB)
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
def uvfeat(row,backward=True):
 x=readwav(row['path']);f=frames_from_pcm(x);e=f[:,CEP];ids=np.where(e>=e.max()+np.log(.005))[0];a=max(0,int(ids[0])-6);b=min(len(f),int(ids[-1])+7);tr=f[a:b]
 z=cmvn(tr)[:,:CEP];z=z/(z.std(0)+1e-6);base=z[:,:13]*SM.W
 ee=tr[:,CEP].astype(float);zc=tr[:,CEP+1].astype(float)
 n=(len(base)//2)*2;base=base[:n].reshape(n//2,2,13).mean(1);ee=ee[:n].reshape(n//2,2).mean(1);zc=zc[:n].reshape(n//2,2).mean(1)
 ee=(ee-ee.mean())/(ee.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
 out=np.concatenate([base,.5*ee[:,None],.5*zc[:,None]],axis=1)
 d=np.zeros_like(out[:,:13])
 if backward:d[1:]=out[1:,:13]-out[:-1,:13]
 else:
  for i in range(len(out)):
   p=out[i-1,:13] if i else out[i,:13];q=out[i+1,:13] if i+1<len(out) else out[i,:13];d[i]=(q-p)*.5
 return np.concatenate([out,d],axis=1)
for mode in [True,False]:
 t0=time.time();feats=[uvfeat(x,mode) for x in rows];templates=[];vars=[]
 for lab in sorted(set(x['label'] for x in rows)):
  ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab];cen=dba([feats[i] for i in ids],iters=4);templates.append({'label':lab,'frames':cen});vars.append(HB.template_variance(feats,ids,cen))
 validx=[i for i,x in enumerate(rows) if x['split']=='validation'];true=[rows[i]['label'] for i in validx];labs=[x['label'] for x in templates]
 X,Xl=HB.packfixed([feats[i] for i in validx],120);T,Tl=HB.packfixed([x['frames'] for x in templates],120);V,_=HB.packfixed(vars,120)
 for floor in [.7,.3,.2]:
  S=HB.eval_weighted(X,Xl,T,Tl,V,floor,8);pred=np.argmin(S,1);acc=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);top5=sum(true[i] in [labs[x] for x in np.argsort(S[i])[:5]] for i in range(len(true)))/len(true)
  print('backward' if mode else 'centered','floor',floor,'acc',acc,'top5',top5,'sec',time.time()-t0,flush=True)
  if floor==.3:
   zt=np.load('/tmp/msw100-teacher-var-validation.npz',allow_pickle=True);St=zt['S']
   res=[]
   for w in np.linspace(.1,.4,13):
    Zs=(S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9);Zt=(St-St.mean(1,keepdims=True))/(St.std(1,keepdims=True)+1e-9);Z=(1-w)*Zs+w*Zt
    pred=np.argmin(Z,1);acc2=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);res.append((acc2,float(w)))
   print(' combo',sorted(res,reverse=True)[:4],flush=True)
   np.savez('/tmp/msw100-uv-variance-validation-'+('backward' if mode else 'centered')+'.npz',S=S,labs=np.array(labs),true=np.array(true))
