# Compare raw TDT-event word intervals with constrained token/blank curve-DP intervals.
import sys,json,pickle
import numpy as np
sys.path.insert(0,'/tmp')
import anti_lexicon_lib as AL
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
from test_curve_dp_segmentation import curve_dp
from test_boundary_shift_oracle import load_model,make_builder
from test_neighbor_oracle_competition import basefor
from build_fleurs_phone_rules import load_entries,piece_groups

def intervals_curve(trace):
 x=json.load(open(trace['prefix']+'.final.json'));ev=[z for z in x.get('forced_events',[]) if not z.get('blank')];pieces=[z.get('piece','') for z in ev];groups=piece_groups(pieces);words=trace['normalized_text'].split();tok,blk,T=B.curves(x);arr,score=curve_dp(tok.astype(np.float32),blk.astype(np.float32));bounds={int(z[0]):(int(z[1]),int(z[2])) for z in arr}
 out=[]
 for wi,(ga,gb) in enumerate(groups):
  if wi>=len(words) or ga not in bounds or gb-1 not in bounds:continue
  out.append((words[wi],bounds[ga][0],bounds[gb-1][1]))
 return out

def evaluate(shift=-10,pad=4):
 model,pmf,a=load_model('/tmp/triphone-gaussian-hiddenflux22-16-adapttrain.pkl');entries=load_entries();build0=make_builder(model,pmf,entries,'adaptive');neigh=pickle.load(open('/tmp/antilexicon-neighbors-msw100.pkl','rb'))['neighbors']
 rows=[]
 for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl'):
  r=json.loads(x)
  if r['split']=='validation':rows.append(r)
 traces={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')};cache={}
 def seq(w,T):
  if (w,T) not in cache:cache[w,T]=build0(w,T)
  return cache[w,T]
 res=[]
 for r in rows:
  Z,ta,tb=basefor(r['path'])
  for w,ea,eb in intervals_curve(traces[r['id']]):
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
 return {'n':len(res),'targetwin':float(np.mean(margins<=0)),'median_margin':float(np.median(margins)),'examples':sorted(res,key=lambda x:x[0],reverse=True)[:5]}
if __name__=='__main__':
 r=evaluate();print({k:v for k,v in r.items() if k!='examples'});print(r['examples'])
