# Validation-only exact-exemplar DTW diagnostic. Tests whether prototype averaging is the bottleneck.
import sys,json,numpy as np,time,pickle,os,hashlib
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_causal_speech_rules as C
import importlib.util
from dtw_numba import pack,dtw_matrix_band
spec=importlib.util.spec_from_file_location('HB','/home/ubuntu/repos/Tiny/research/rules-blood/scripts/build_hybrid_msw100_variance_rules.py');HB=importlib.util.module_from_spec(spec);spec.loader.exec_module(HB)
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl')
cache='/tmp/msw100-alltrain-speech-feats.pkl';t0=time.time()
if os.path.exists(cache):feats=pickle.load(open(cache,'rb'))
else:
 mean,scales=C.pooled_stats(rows);feats=[HB.speech_feature(x,mean,scales,.05) for x in rows];pickle.dump(feats,open(cache,'wb'))
print('features',len(feats),'sec',time.time()-t0,flush=True)
labs=sorted(set(x['label'] for x in rows));validx=[i for i,x in enumerate(rows) if x['split']=='validation'];true=np.array([rows[i]['label'] for i in validx]);X,Xl=pack([feats[i] for i in validx],120)
zt=np.load('/tmp/msw100-teacher-var-validation.npz',allow_pickle=True);St=zt['S']
for m in [1,3,5,10,20]:
 ids=[];tlab=[]
 for lab in labs:
  rr=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab]
  # deterministic speaker-diverse order already unique speakers; hash ordering avoids first-speaker bias
  rr=sorted(rr,key=lambda i:(hash(rows[i]['speaker_id']+rows[i]['id']),rows[i]['id']))[:m]
  ids.extend(rr);tlab.extend([lab]*len(rr))
 T,Tl=pack([feats[i] for i in ids],120);D=dtw_matrix_band(X,Xl,T,Tl,8,False)
 S=np.full((len(validx),len(labs)),1e9)
 for j,lab in enumerate(labs):
  ix=[q for q,x in enumerate(tlab) if x==lab];S[:,j]=D[:,ix].min(1)
 pred=np.array([labs[x] for x in np.argmin(S,1)]);acc=np.mean(pred==true);top5=np.mean([true[i] in [labs[x] for x in np.argsort(S[i])[:5]] for i in range(len(true))])
 res=[]
 for w in [.2,.3,.4]:
  Zs=(S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9);Zt=(St-St.mean(1,keepdims=True))/(St.std(1,keepdims=True)+1e-9);Z=(1-w)*Zs+w*Zt;pr=np.array([labs[x] for x in np.argmin(Z,1)]);res.append((np.mean(pr==true),w))
 print('exemplars',m,'templates',len(ids),'acc',acc,'top5',top5,'combo',sorted(res,reverse=True)[:2],'sec',time.time()-t0,flush=True)
 np.savez(f'/tmp/msw100-exemplar{m}-validation.npz',S=S,labs=np.array(labs),true=true)
