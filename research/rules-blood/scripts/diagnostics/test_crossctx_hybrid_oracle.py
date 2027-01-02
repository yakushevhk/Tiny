# Validation fusion of word-boundary triphone and cross-word-context backoff Gaussian costs.
import sys,json,pickle,time
import numpy as np
sys.path.insert(0,'/tmp')
import anti_lexicon_lib as AL
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from build_fleurs_phone_rules import load_entries
from test_boundary_shift_oracle import load_model as load_wb,make_builder
from test_crossctx_oracle_competition import load as load_cc,make_seq,row_positions,basefor

def evaluate(weight=1.0,shift=-10,pad=4):
 wm,wpmf,wa=load_wb('/tmp/triphone-gaussian-hiddenflux22-16-adapttrain.pkl');entries=load_entries();wbuild=make_builder(wm,wpmf,entries,'adaptive')
 cm,cpmf,ca=load_cc('/tmp/triphone-gaussian-crossctx22-backoff32.pkl');neigh=pickle.load(open('/tmp/antilexicon-neighbors-msw100.pkl','rb'))['neighbors']
 rows=[]
 for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl'):
  r=json.loads(x)
  if r['split']=='validation':rows.append(r)
 traces={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
 wc={};ccache={}
 def ws(word,T):
  key=(word,T)
  if key not in wc:wc[key]=wbuild(word,T)
  return wc[key]
 def cs(word,left,right,T):
  key=(word,left,right,T)
  if key not in ccache:ccache[key]=make_seq(cm,cpmf,entries,word,left,right,T)
  return ccache[key]
 res=[]
 for row in rows:
  trace=traces[row['id']];words=trace['normalized_text'].split();wph=[[p.casefold() for p in entries[w]] if w in entries else None for w in words];Z,ta,tb=basefor(row['path'])
  for wi,w,ea,eb in row_positions(row,trace):
   if w not in neigh:continue
   fa=max(0,int(round(ea*4-14-ta))+shift-pad);fb=min(len(Z),max(fa+2,int(round(eb*4-14-ta))+shift+pad));Zi=Z[fa:fb]
   if len(Zi)<4:continue
   left=wph[wi-1][-1] if wi>0 and wph[wi-1] else '<w>';right=wph[wi+1][0] if wi+1<len(wph) and wph[wi+1] else '</w>'
   def costs(word):
    s,t,f=ws(word,len(Zi));cw=AL.strict_cost_mixed(Zi,np.array(s,dtype=np.int64),np.array(t,dtype=np.int64),*wa)
    ss,tt,mm=cs(word,left,right,len(Zi));cc=AL.strict_cost_mixed(Zi,np.array(ss,dtype=np.int64),np.array(tt,dtype=np.int64),*ca)
    return cw,cc
   tw,tc0=costs(w)
   comps=[]
   for x in neigh[w][:12]:
    bw,bc0=costs(x['word'])
    if bw<1e80 or bc0<1e80:comps.append((bw,bc0,x['word']))
   if comps:
    fuse=lambda a,b:(a if a<1e80 else b*weight)+(weight*b if a<1e80 else 0)
    target=fuse(tw,tc0);bc,bwbest=min((fuse(x,y),z) for x,y,z in comps);res.append((target-bc,target,bc,w,bwbest,len(Zi)))
 margins=np.array([x[0] for x in res])
 return {'n':len(res),'targetwin':float(np.mean(margins<=0)),'median_margin':float(np.median(margins)),'weight':weight,'examples':sorted(res,key=lambda x:x[0],reverse=True)[:5]}
if __name__=='__main__':
 for wt in [.5,1,2]:
  r=evaluate(wt);print({k:v for k,v in r.items() if k!='examples'},flush=True);print(r['examples'][:2],flush=True)
