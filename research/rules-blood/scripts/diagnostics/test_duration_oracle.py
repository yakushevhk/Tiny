# Validation oracle for explicit semi-Markov duration penalties in compositional Gaussian decoding.
import sys,json,pickle
import numpy as np
sys.path.insert(0,'/tmp')
import anti_lexicon_lib as AL
from duration_dp import strict_cost_duration
from test_boundary_shift_oracle import load_model,make_builder
from test_neighbor_oracle_competition import basefor,intervals
from build_fleurs_phone_rules import load_entries

def evaluate(mean=4.0,spread=4.0,lam=1.0,shift=-10,pad=4):
 model,pmf,a=load_model('/tmp/triphone-gaussian-hiddenflux22-16-adapttrain.pkl');entries=load_entries();build0=make_builder(model,pmf,entries,'adaptive');neigh=pickle.load(open('/tmp/antilexicon-neighbors-msw100.pkl','rb'))['neighbors']
 rows=[]
 for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl'):
  r=json.loads(x)
  if r['split']=='validation':rows.append(r)
 traces={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
 cache={}
 def seq(w,T):
  key=(w,T)
  if key not in cache:cache[key]=build0(w,T)
  return cache[key]
 res=[]
 for r in rows:
  Z,ta,tb=basefor(r['path'])
  for w,ea,eb in intervals(r,traces[r['id']]):
   if w not in neigh:continue
   fa=max(0,int(round(ea*4-14-ta))+shift-pad);fb=min(len(Z),max(fa+2,int(round(eb*4-14-ta))+shift+pad));Zi=Z[fa:fb]
   if len(Zi)<4:continue
   s,t,f=seq(w,len(Zi));tc=strict_cost_duration(Zi,np.array(s,dtype=np.int64),np.array(t,dtype=np.int64),*a,mean,spread,lam)
   if tc>=1e80:continue
   comps=[]
   for x in neigh[w][:12]:
    ss,tt,ff=seq(x['word'],len(Zi));cc=strict_cost_duration(Zi,np.array(ss,dtype=np.int64),np.array(tt,dtype=np.int64),*a,mean,spread,lam)
    if cc<1e80:comps.append((cc,x['word']))
   if comps:
    bc,bw=min(comps);res.append((tc-bc,tc,bc,w,bw,len(Zi),len(s)))
 margins=np.array([x[0] for x in res])
 return {'n':len(res),'targetwin':float(np.mean(margins<=0)),'median_margin':float(np.median(margins)),'infdrop':160-len(res),'mean':mean,'spread':spread,'lam':lam,'examples':sorted(res,key=lambda x:x[0],reverse=True)[:5]}
if __name__=='__main__':
 for lam in [0.25,0.5,1.0,2.0]:
  r=evaluate(4.0,4.0,lam);print({k:v for k,v in r.items() if k!='examples'},flush=True);print(r['examples'][:2],flush=True)
