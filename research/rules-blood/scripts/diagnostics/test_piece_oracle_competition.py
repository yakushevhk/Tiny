# Oracle neighbor competition for teacher-aligned BPE-piece Gaussian units.
import sys,json,pickle,time
import numpy as np
sys.path.insert(0,'/tmp')
import anti_lexicon_lib as AL
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from build_fleurs_phone_rules import load_entries
from validate_tokenizer_roundtrip import encode_word
from test_neighbor_oracle_competition import basefor,intervals

def load_piece_tokens():
 inv=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/inventory/tokenizer-vocabulary-3104.json'));pieces=[p['piece'] for p in inv['pieces']]
 # Shared + first-language + Russian range as in upstream; harmless extra pieces simply do not match Cyrillic.
 allowed=[i for i in range(32+1024)]+list(range(32+1024,32+2048));allowed=[i for i in allowed if i<len(pieces) and i not in (0,12) and pieces[i] and not pieces[i].startswith('<') and not any(c in pieces[i] for c in 'ґҐ')]
 return pieces,allowed

def load_model(path):
 model=pickle.load(open(path,'rb'));var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1
 arrays=(model['mu'].astype(np.float32),(1/var).astype(np.float32),np.log(var).astype(np.float32),model['weights'].astype(np.float32),model['mu'].astype(np.float32),(1/var).astype(np.float32),np.log(var).astype(np.float32),model['weights'].astype(np.float32))
 return model,arrays

def make_seq(model,pieces,allowed,w):
 ids=encode_word(pieces,allowed,w)
 if ids is None:return [],0
 ni={k:i for i,k in enumerate(model['names'])};nph=model['nphases'];seq=[];missing=0
 for ti in ids:
  p=pieces[ti].casefold();n=nph.get(p,3);keys=[p+'#p'+str(q) for q in range(n)]
  if all(k in ni for k in keys):seq.extend(ni[k] for k in keys)
  else:missing+=1
 return seq,missing

def evaluate(mp='/tmp/piece-gaussian22-16-adapttrain.pkl',shift=-10,pad=4):
 t0=time.time();model,a=load_model(mp);pieces,allowed=load_piece_tokens();neigh=pickle.load(open('/tmp/antilexicon-neighbors-msw100.pkl','rb'))['neighbors']
 rows=[]
 for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl'):
  r=json.loads(x)
  if r['split']=='validation':rows.append(r)
 traces={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
 cache={}
 def seq(w):
  if w not in cache:cache[w]=make_seq(model,pieces,allowed,w)
  return cache[w]
 res=[];nomodel=set()
 for r in rows:
  Z,ta,tb=basefor(r['path'])
  for w,ea,eb in intervals(r,traces[r['id']]):
   if w not in neigh:continue
   fa=max(0,int(round(ea*4-14-ta))+shift-pad);fb=min(len(Z),max(fa+2,int(round(eb*4-14-ta))+shift+pad));Zi=Z[fa:fb]
   if len(Zi)<4:continue
   s,mis=seq(w)
   if len(s)<2 or len(s)>len(Zi):nomodel.add(w);continue
   tc=AL.strict_cost_mixed(Zi,np.array(s,dtype=np.int64),np.zeros(len(s),dtype=np.int64),*a)
   if tc>=1e80:continue
   comps=[]
   for x in neigh[w][:12]:
    ss,mm=seq(x['word'])
    if len(ss)<2 or len(ss)>len(Zi):continue
    cc=AL.strict_cost_mixed(Zi,np.array(ss,dtype=np.int64),np.zeros(len(ss),dtype=np.int64),*a)
    if cc<1e80:comps.append((cc,x['word']))
   if comps:
    bc,bw=min(comps);res.append((tc-bc,tc,bc,w,bw,len(Zi),len(s),mis))
 margins=np.array([x[0] for x in res]) if res else np.array([])
 out={'n':len(res),'targetwin':float(np.mean(margins<=0)) if len(res) else 0,'median_margin':float(np.median(margins)) if len(res) else 0,'nomodel':sorted(nomodel),'sec':time.time()-t0,'examples':sorted(res,key=lambda x:x[0],reverse=True)[:5]}
 print(mp,'shift',shift,'pad',pad,{k:v for k,v in out.items() if k!='examples'},flush=True);print('examples',out['examples'][:3],flush=True)
 return out
if __name__=='__main__':evaluate()
