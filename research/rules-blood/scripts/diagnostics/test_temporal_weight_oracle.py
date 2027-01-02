# Sweep explicit temporal-context precision weights in continuous triphone Gaussian scoring.
# Equal per-dimension log-det constants cancel in class competition, so this is a controlled
# weighting of center vs neighboring frames rather than a neural/model weight change.
import sys,json,pickle
import numpy as np
sys.path.insert(0,'/tmp')
import anti_lexicon_lib as AL
from test_boundary_shift_oracle import load_model as lm0,make_builder
from test_neighbor_oracle_competition import basefor,intervals
from build_fleurs_phone_rules import load_entries

def load_weighted(path,prof):
 model,pmf,a=lm0(path);mu,ivar,logn,w,pmu,pivar,plogn,pw=a
 tw=np.array(prof,np.float32);rep=np.tile(np.repeat(tw,15),(model['mu'].shape[-1]//195))
 # model dims exactly 195 for ctx6
 ivar2=ivar*np.tile(np.repeat(tw,15),(ivar.shape[-1]//195))
 return model,pmf,(mu,ivar2,logn,w,pmu,pivar,plogn,pw)

def evaluate(prof,shift=-10,pad=4):
 model,pmf,a=load_weighted('/tmp/triphone-gaussian-hiddenflux22-16-adapttrain.pkl',prof);entries=load_entries();build0=make_builder(model,pmf,entries,'adaptive');neigh=pickle.load(open('/tmp/antilexicon-neighbors-msw100.pkl','rb'))['neighbors']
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
   s,t,f=seq(w,len(Zi));tc=AL.strict_cost_mixed(Zi,np.array(s,dtype=np.int64),np.array(t,dtype=np.int64),*a)
   if tc>=1e80:continue
   comps=[]
   for x in neigh[w][:12]:
    ss,tt,ff=seq(x['word'],len(Zi));cc=AL.strict_cost_mixed(Zi,np.array(ss,dtype=np.int64),np.array(tt,dtype=np.int64),*a)
    if cc<1e80:comps.append((cc,x['word']))
   if comps:
    bc,bw=min(comps);res.append((tc-bc,tc,bc,w,bw,len(Zi),len(s)))
 margins=np.array([x[0] for x in res])
 return {'n':len(res),'targetwin':float(np.mean(margins<=0)),'median_margin':float(np.median(margins)),'examples':sorted(res,key=lambda x:x[0],reverse=True)[:3]}
if __name__=='__main__':
 profiles={
 'uniform':[1]*13,
 'center2':[.25,.25,.5,.5,1,2,4,2,1,.5,.5,.25,.25],
 'center1':[.5,.5,.5,.5,1,1,2,1,1,.5,.5,.5,.5],
 'edge2':[2,2,1,1,.5,.5,.25,.5,.5,1,1,2,2],
 'rampfuture':[.25,.25,.5,.5,1,1,1,1,2,2,4,4,4],
 'ramppast':[4,4,4,2,2,1,1,1,1,.5,.5,.25,.25]}
 for name,p in profiles.items():
  r=evaluate(p);print(name,{k:v for k,v in r.items() if k!='examples'},flush=True);print(r['examples'][:1],flush=True)
