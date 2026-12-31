# Validation oracle fusion of triphone and teacher-piece explicit Gaussian costs.
import sys,json,pickle,time
import numpy as np
sys.path.insert(0,'/tmp')
import anti_lexicon_lib as AL
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from validate_tokenizer_roundtrip import encode_word
from test_neighbor_oracle_competition import basefor,intervals
from test_boundary_shift_oracle import load_model as load_tri,make_builder
from test_piece_oracle_competition import load_piece_tokens,load_model as load_piece,make_seq as make_pseq
from build_fleurs_phone_rules import load_entries

def evaluate(weight=1.0,shift=-10,pad=4):
 tm,pmf,ta=load_tri('/tmp/triphone-gaussian-hiddenflux22-16-adapttrain.pkl');entries=load_entries();build=make_builder(tm,pmf,entries,'adaptive')
 pm,pa=load_piece('/tmp/piece-gaussian22-16-adapttrain.pkl');pieces,allowed=load_piece_tokens();neigh=pickle.load(open('/tmp/antilexicon-neighbors-msw100.pkl','rb'))['neighbors']
 rows=[]
 for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl'):
  r=json.loads(x)
  if r['split']=='validation':rows.append(r)
 traces={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
 tc={};pc={}
 def tri(w,T):
  key=(w,T)
  if key not in tc:
   s,t,f=build(w,T);tc[key]=(s,t)
  return tc[key]
 def piece(w):
  if w not in pc:pc[w]=make_pseq(pm,pieces,allowed,w)
  return pc[w]
 res=[]
 for r in rows:
  Z,tri_a,tri_b=basefor(r['path'])
  for w,ea,eb in intervals(r,traces[r['id']]):
   if w not in neigh:continue
   fa=max(0,int(round(ea*4-14-tri_a))+shift-pad);fb=min(len(Z),max(fa+2,int(round(eb*4-14-tri_a))+shift+pad));Zi=Z[fa:fb]
   if len(Zi)<4:continue
   def costs(word):
    s,t=tri(word,len(Zi));ct=AL.strict_cost_mixed(Zi,np.array(s,dtype=np.int64),np.array(t,dtype=np.int64),*ta)
    ps,mis=piece(word)
    if len(ps)<2 or len(ps)>len(Zi):cp=1e80
    else:cp=AL.strict_cost_mixed(Zi,np.array(ps,dtype=np.int64),np.zeros(len(ps),dtype=np.int64),*pa)
    return ct,cp
   tt,tp=costs(w)
   if tt>=1e80 and tp>=1e80:continue
   comps=[]
   for x in neigh[w][:12]:
    bt,bp=costs(x['word'])
    if bt<1e80 or bp<1e80:comps.append((bt,bp,x['word']))
   if not comps:continue
   def fuse(c1,c2):
    # Missing piece score falls back to triphone; otherwise weighted sum. Both are per-frame costs.
    if c2>=1e80:return c1
    if c1>=1e80:return c2*weight
    return c1+weight*c2
   target=fuse(tt,tp);bc,bw=min((fuse(a,b),w2) for a,b,w2 in comps);res.append((target-bc,target,bc,w,bw,len(Zi)))
 margins=np.array([x[0] for x in res])
 out={'n':len(res),'targetwin':float(np.mean(margins<=0)),'median_margin':float(np.median(margins)),'weight':weight,'examples':sorted(res,key=lambda x:x[0],reverse=True)[:5]}
 print('fusion weight',weight,{k:v for k,v in out.items() if k!='examples'},flush=True);print(out['examples'][:2],flush=True)
 return out
if __name__=='__main__':
 for w in [.5,1,2]:evaluate(w)
