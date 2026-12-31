# Validation-only adaptive temporal-resolution experiment: fast utterances use unaveraged frames,
# slower utterances use avg2 smoothing. Selection uses only causal input duration after endpointing.
import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_causal_speech_rules as C
from build_rule_artifacts import dba,readwav
from msc_features import frames_from_pcm,CEP
import importlib.util
spec=importlib.util.spec_from_file_location('HB','/home/ubuntu/repos/Tiny/research/rules-blood/scripts/build_hybrid_msw100_variance_rules.py');HB=importlib.util.module_from_spec(spec);spec.loader.exec_module(HB)
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl')
def featraw(z,mean,scales,alpha,avg):
 c=z[:,:13].astype(float).copy();m=mean.copy();base=np.empty_like(c)
 for i in range(len(c)):
  m=(1.0-alpha)*m+alpha*c[i];base[i]=(c[i]-m)/scales
 base=base*SM.W;ee=z[:,13].astype(float);zc=z[:,14].astype(float)
 if avg>1:
  n=(len(base)//avg)*avg;base=base[:n].reshape(n//avg,avg,13).mean(1);ee=ee[:n].reshape(n//avg,avg).mean(1);zc=zc[:n].reshape(n//avg,avg).mean(1)
 ee=(ee-ee.mean())/(ee.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
 out=np.concatenate([base,.5*ee[:,None],.5*zc[:,None]],axis=1);d=np.zeros_like(out[:,:13]);d[1:]=out[1:,:13]-out[:-1,:13]
 return np.concatenate([out,d],axis=1)
def dur(x):
 f=frames_from_pcm(readwav(x['path']));e=f[:,CEP];ids=np.where(e>=e.max()+np.log(.02))[0];return (ids[-1]-ids[0]+1)*.01
t0=time.time();mean,scales=C.pooled_stats(rows);raws=[C.trimmed(x) for x in rows];durs=np.array([dur(x) for x in rows]);print('raw sec',time.time()-t0,flush=True)
labs=sorted(set(x['label'] for x in rows));validx=[i for i,x in enumerate(rows) if x['split']=='validation'];true=np.array([rows[i]['label'] for i in validx])
outs={}
for avg in [1,2]:
 feats=[featraw(z,mean,scales,.05,avg) for z in raws]
 templates=[]
 for lab in labs:
  ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab]
  cen=dba([feats[i] for i in ids],iters=4);templates.append({'label':lab,'frames':cen,'variance':HB.template_variance(feats,ids,cen)})
 X,Xl=HB.packfixed([feats[i] for i in validx],240);T,Tl=HB.packfixed([x['frames'] for x in templates],240);V,_=HB.packfixed([x['variance'] for x in templates],240)
 S=HB.eval_weighted(X,Xl,T,Tl,V,.3,8);pred=np.array([labs[x] for x in np.argmin(S,1)]);acc=np.mean(pred==true)
 print('avg',avg,'acc',acc,'sec',time.time()-t0,flush=True);outs[avg]=(S,pred)
for lo,hi in [(0,.18),(.18,.25),(.25,.35),(.35,1)]:
 ix=np.array([i for i,x in enumerate(durs[validx]) if lo<=x<hi])
 print('range',lo,hi,len(ix),'avg1',np.mean(outs[1][1][ix]==true[ix]),'avg2',np.mean(outs[2][1][ix]==true[ix]),flush=True)
# validation-only threshold sweep for explicit adaptive selection
for th in [.16,.18,.2,.22,.25,.3,.35]:
 vd=durs[validx];sel=np.where(vd<th,outs[1][1],outs[2][1]);print('adaptive th',th,'acc',np.mean(sel==true),flush=True)
np.savez('/tmp/msw100-adaptive-rate-validation.npz',S1=outs[1][0],S2=outs[2][0],labs=np.array(labs),true=true,durs=durs[validx])
