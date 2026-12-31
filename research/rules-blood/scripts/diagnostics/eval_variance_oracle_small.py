# Small continuous oracle variance-calibration sweep for the robusttrim22 explicit Gaussian.
import sys,json,numpy as np,pickle
sys.path.insert(0,'/tmp');sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import anti_lexicon_lib as AL
src=open('/tmp/diag_filler_components.py').read();prefix=src[:src.index('from test_continuous_unigram_beam import')];exec(prefix)
from test_boundary_shift_oracle import make_builder
from build_fleurs_phone_rules import load_entries
model=pickle.load(open('/tmp/triphone-gaussian-robusttrim22-16-adapttrain.pkl','rb'));pmf=pickle.load(open('/tmp/fleurs-phone-backoff-robusttrim22-mix16.pkl','rb'));entries=load_entries();buildseq=make_builder(model,pmf,entries,'adaptive')
targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
rows=[json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl') if json.loads(x)['split']=='validation'];tr={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
items=[]
for r in rows[:12]:
 Z,ta=feat_ta(r)
 for w,aa,bb in target_intervals(r,tr[r['id']],ta):
  if w not in targets:continue
  aa=max(0,aa);bb=min(len(Z)-1,bb);Zi=Z[aa:bb+1]
  if len(Zi)>=4:items.append((r['id'],w,Zi))
print('items',len(items),flush=True)
pmu=pmf['mu'].astype(np.float32);pvar=np.maximum(pmf['var'],1e-5);pi=(1/pvar).astype(np.float32);pl=np.log(pvar).astype(np.float32);pw=pmf['weights'].astype(np.float32)
cache={}
def costseq(w,Zi,a):
 key=(w,len(Zi))
 if key not in cache:
  s,t,fb=buildseq(w,len(Zi));cache[key]=(np.array(s,dtype=np.int64),np.array(t,dtype=np.int64))
 s,t=cache[key];return AL.strict_cost_mixed(Zi,s,t,*a)
for scale in [0.25,0.5,0.75,1.0,1.5,2.0]:
 var=np.maximum(model['var']*scale-0.03,1e-5)+0.1;a=(model['mu'].astype(np.float32),(1/var).astype(np.float32),np.log(var).astype(np.float32),model['weights'].astype(np.float32),pmu,pi,pl,pw)
 vals=[]
 for rid,w,Zi in items:vals.append((costseq(w,Zi,a),rid,w,len(Zi)))
 print('scale',scale,'mean',round(float(np.mean([x[0] for x in vals])),2),'median',round(float(np.median([x[0] for x in vals])),2),'q',np.round(np.quantile([x[0] for x in vals],[0,.25,.5,.75,1]),1).tolist(),flush=True)
 print(' examples',[(r,w,round(c,1)) for c,r,w,l in vals[:8]],flush=True)
