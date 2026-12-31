# Compare compact speech/OOV filler candidates on oracle target intervals.
import sys,json,numpy as np,pickle
sys.path.insert(0,'/tmp');sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
# reuse only function definitions by executing the prefix before model loading
src=open('/tmp/diag_filler_components.py').read();prefix=src[:src.index('from test_continuous_unigram_beam import')]
exec(prefix)
from test_continuous_unigram_beam import filler_frames
targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
rows=[json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl') if json.loads(x)['split']=='validation'];tr={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
fillers={}
for name,path in [('oov16','/tmp/fleurs-oov-filler-gmm16.pkl'),('oov32','/tmp/fleurs-oov-filler-gmm32.pkl'),('msw16','/tmp/fleurs-msw-filler-gmm16.pkl'),('merged24','/tmp/fleurs-merged-low35-speech-filler.pkl'),('merged40','/tmp/fleurs-merged-low35-speech32-filler.pkl')]:
 fm=pickle.load(open(path,'rb'));fillers[name]=(fm['means'].astype(np.float32),(1/np.maximum(fm['variances'].astype(np.float32),1e-5)).astype(np.float32),np.log(np.maximum(fm['variances'].astype(np.float32),1e-5)).astype(np.float32),fm['log_weights'].astype(np.float32))
for r in rows[:10]:
 Z,ta=feat_ta(r);refs=[x for x in target_intervals(r,tr[r['id']],ta) if x[0] in targets]
 if not refs:continue
 arrs={n:filler_frames(Z,*args) for n,args in fillers.items()}
 print(r['id'],flush=True)
 for w,aa,bb in refs:
  aa=max(0,aa);bb=min(len(Z)-1,bb)
  if bb-aa<3:continue
  print(' ',w,aa,bb,{n:round(float(np.mean(arr[aa:bb+1])),2) for n,arr in arrs.items()})
