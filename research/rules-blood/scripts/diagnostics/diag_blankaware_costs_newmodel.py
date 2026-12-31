# Correct blank-aware oracle target-vs-filler cost diagnostic.
import sys,json,numpy as np,pickle
sys.path.insert(0,'/tmp');sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import anti_lexicon_lib as AL
src=open('/tmp/diag_filler_components.py').read();prefix=src[:src.index('from test_continuous_unigram_beam import')];exec(prefix)
from test_continuous_unigram_beam import filler_frames
from test_boundary_shift_oracle import make_builder
from build_fleurs_phone_rules import load_entries,piece_groups

def target_intervals_blank(row,trace,ta):
 x=json.load(open(trace['prefix']+'.final.json'));pieces=[];segs=[];prev=0
 for z in x.get('forced_events',[]):
  end=int(z['frame'])+1
  if not z.get('blank'):pieces.append(z.get('piece',''));segs.append((prev,end))
  prev=end
 groups=piece_groups(pieces);words=trace['normalized_text'].split();out=[]
 for wi,(ga,gb) in enumerate(groups):
  if wi>=len(words):break
  ea=segs[ga][0];eb=segs[gb-1][1];out.append((words[wi],int(round(ea*4-22-ta)),int(round(eb*4-22-ta))))
 return out
model=pickle.load(open('/tmp/triphone-gaussian-blankaware22-16-adapttrain.pkl','rb'));pmf=pickle.load(open('/tmp/fleurs-phone-backoff-blankaware22-mix16.pkl','rb'));var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1;a=(model['mu'].astype(np.float32),(1/var).astype(np.float32),np.log(var).astype(np.float32),model['weights'].astype(np.float32),pmf['mu'].astype(np.float32),(1/np.maximum(pmf['var'],1e-5)).astype(np.float32),np.log(np.maximum(pmf['var'],1e-5)).astype(np.float32),pmf['weights'].astype(np.float32));entries=load_entries();buildseq=make_builder(model,pmf,entries,'adaptive')
fillers={}
for n,p in [('compact16','/tmp/fleurs-compact-oov-low-filler-robust22-k16.pkl'),('compact32','/tmp/fleurs-compact-oov-low-filler-robust22-k32.pkl'),('speech16','/tmp/fleurs-oov-speech-filler-robust22-kmeans16.pkl')]:
 fm=pickle.load(open(p,'rb'));fillers[n]=(fm['means'].astype(np.float32),(1/np.maximum(fm['variances'].astype(np.float32),1e-5)).astype(np.float32),np.log(np.maximum(fm['variances'].astype(np.float32),1e-5)).astype(np.float32),fm['log_weights'].astype(np.float32))
targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
rows=[json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl') if json.loads(x)['split']=='validation'];tr={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
allrec=[]
for r in rows[:10]:
 Z,ta=feat_ta(r);refs=[x for x in target_intervals_blank(r,tr[r['id']],ta) if x[0] in targets]
 if not refs:continue
 fc={n:filler_frames(Z,*args) for n,args in fillers.items()}
 print(r['id'],flush=True)
 for w,aa,bb in refs:
  aa=max(0,aa);bb=min(len(Z)-1,bb);Zi=Z[aa:bb+1]
  if len(Zi)<4:continue
  s,t,fb=buildseq(w,len(Zi));tc=AL.strict_cost_mixed(Zi,np.array(s,dtype=np.int64),np.array(t,dtype=np.int64),*a)
  vals={n:round(float(np.mean(arr[aa:bb+1])),2) for n,arr in fc.items()};print(' ',w,aa,bb,'target',round(tc,2),'fill',vals,'diff16',round(tc-vals['compact16'],2),flush=True)
  allrec.append((tc,vals['compact16'],w,r['id']))
print('summary mean target compact diff',np.mean([x[0]-x[1] for x in allrec]),'wins',sum(x[0]<=x[1] for x in allrec),'/',len(allrec))
