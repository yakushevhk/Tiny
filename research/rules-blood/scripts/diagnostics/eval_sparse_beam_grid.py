# Position-aware parameter grid for the sparse broad-vocabulary bigram beam.
# Truth requires overlap with teacher-forced target intervals, not merely presence in the transcript.
import sys,json,numpy as np,pickle,time,os
sys.path.insert(0,'/tmp');sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
from build_rule_artifacts import readwav
from msc_features import frames_from_pcm,cmvn,CEP
from eval_unigram_beam_sweep import feat
from test_continuous_unigram_beam import build_lexicon,emissions_lexicon,filler_frames,norm
from bigram_beam_lib import decode_sparse_bigram
from test_boundary_shift_oracle import load_model
from build_fleurs_phone_rules import load_entries
from test_neighbor_oracle_competition import intervals

def speech_segment_robust(feat,rel=0.02,pad=6,min_frames=4,q=0.98):
 if len(feat)==0:return feat,0,0
 e=feat[:,CEP];ref=float(np.quantile(e,q));ids=np.where(e>=ref+np.log(rel))[0]
 if len(ids)==0:return feat,0,len(feat)
 lead=int(os.environ.get("LEADPAD",str(pad))) if "os" in globals() else pad
 a=max(0,int(ids[0])-lead);b=min(len(feat),int(ids[-1])+pad+1)
 if b-a<min_frames:
  c=(a+b)//2;a=max(0,c-min_frames//2);b=min(len(feat),a+min_frames)
 return feat[a:b],a,b

def feat_ta(r):
 raw=frames_from_pcm(readwav(r['path']));tr,ta,tb=speech_segment_robust(raw)
 z=cmvn(tr)[:,:CEP];sd=z.std(axis=0)+1e-6;base=z/sd
 w=np.array([1.0]*5+[0.55]*8);cep=base[:,:13]*w
 e=tr[:,CEP].astype(float);zc=tr[:,CEP+1].astype(float)
 e=(e-e.mean())/(e.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
 base=np.concatenate([cep,(0.5*e)[:,None],(0.5*zc)[:,None]],axis=1)
 pad=np.pad(base,((6,6),(0,0)),mode='edge')
 Z=np.stack([np.concatenate([pad[i+j] for j in range(13)]) for i in range(len(base))],axis=0).astype(np.float32)
 return Z,ta

def target_intervals(row,trace,ta):
 # Blank-aware teacher segmentation. Non-blank-only timelines incorrectly assign inter-word
 # blank frames to the following word; including blank events keeps pauses out of target intervals.
 x=json.load(open(trace['prefix']+'.final.json'));allz=x.get('forced_events',[]);pieces=[];segs=[];prev=0
 for z in allz:
  end=int(z['frame'])+1
  if not z.get('blank'):
   pieces.append(z.get('piece',''));segs.append((prev,end))
  prev=end
 from build_fleurs_phone_rules import piece_groups
 groups=piece_groups(pieces);words=trace['normalized_text'].split();out=[]
 for wi,(ga,gb) in enumerate(groups):
  if wi>=len(words):break
  ea=segs[ga][0];eb=segs[gb-1][1]
  out.append((words[wi],int(round(ea*4-22-ta)),int(round(eb*4-22-ta))))
 return out

def overlap(aa,bb,cc,dd):
 # coverage of the teacher reference interval; a six-frame fragment inside a 49-frame
 # reference must not count as a correct word detection.
 inter=max(0,min(bb,dd)-max(aa,cc)+1);den=max(1,dd-cc+1);return inter/den

def load_robust_model():
 model=pickle.load(open('/tmp/triphone-gaussian-robusttrim22-16-adapttrain.pkl','rb'));pmf=pickle.load(open('/tmp/fleurs-phone-backoff-robusttrim22-mix16.pkl','rb'))
 var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1
 arrays=(model['mu'].astype(np.float32),(1/var).astype(np.float32),np.log(var).astype(np.float32),model['weights'].astype(np.float32),pmf['mu'].astype(np.float32),(1/np.maximum(pmf['var'],1e-5)).astype(np.float32),np.log(np.maximum(pmf['var'],1e-5)).astype(np.float32),pmf['weights'].astype(np.float32))
 return model,pmf,arrays
lm=dict(np.load('/tmp/ruwiki-sparse-lm-alpha3.npz'));vocab=list(map(str,lm['vocab']));entries=load_entries();model,pmf,a=load_robust_model();lex=build_lexicon(vocab,entries,model,pmf)
fm=pickle.load(open('/tmp/fleurs-phonebackoff-robust22-low35-filler.pkl','rb'));fargs=(fm['means'].astype(np.float32),(1/np.maximum(fm['variances'].astype(np.float32),1e-5)).astype(np.float32),np.log(np.maximum(fm['variances'].astype(np.float32),1e-5)).astype(np.float32),fm['log_weights'].astype(np.float32))
targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
rows=[json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl') if json.loads(x)['split']=='validation'];tr={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
pos=[];neg=[]
for r in rows:
 ref=target_intervals(r,tr[r['id']],0);reft=set(w for w,a,b in ref)&targets
 if reft and len(pos)<4:pos.append(r)
 elif not reft and len(neg)<4:neg.append(r)
 if len(pos)>=4 and len(neg)>=4:break
sel=pos+neg
print('rows',[(r['id'],'pos' if r in pos else 'neg') for r in sel],flush=True)
cache=[]
for r in sel:
 Z,ta=feat_ta(r);emi,emap=emissions_lexicon(Z,lex,*a);fc=filler_frames(Z,*fargs);refs=[x for x in target_intervals(r,tr[r['id']],ta) if x[0] in targets]
 cache.append((r,Z,emi,emap,fc,refs))
 print('cached',r['id'],'frames',len(Z),'refs',refs,flush=True)
params=[
 (50,20,2,10,0),
 (50,20,2,10,20),
 (50,40,2,10,20),
 (50,20,2,1e30,20),
]
for wip,fp,lms,skip,advpen in params:
 agg={'tp':0,'ref':0,'fa':0,'negrows':0,'negfa':0,'events':0}
 details=[]
 for r,Z,emi,emap,fc,refs in cache:
  out=decode_sparse_bigram(Z,lex,emi,fc,lm,wip=wip,fp=fp,lmscale=lms,skip=skip,emap=emap,advpen=advpen)
  tev=[]
  for w,aa,bb in out['events']:
   word=vocab[w]
   if word not in targets:continue
   good=any(word==rw and overlap(aa,bb,ra,rb)>=0.3 for rw,ra,rb in refs)
   tev.append((word,aa,bb,good))
  tp=sum(x[3] for x in tev);fa=sum(not x[3] for x in tev)
  agg['tp']+=tp;agg['fa']+=fa;agg['ref']+=len(refs);agg['events']+=len(out['events'])
  if not refs:agg['negrows']+=1;agg['negfa']+=len(tev)
  details.append((r['id'],tev,refs))
 print('PARAM',wip,fp,lms,skip,advpen,agg,'recall',round(agg['tp']/max(1,agg['ref']),3),'negfa/row',round(agg['negfa']/max(1,agg['negrows']),3),flush=True)
 print(' examples',details[:2],flush=True)
 pickle.dump({'params':(wip,fp,lms,skip,advpen),'details':details,'agg':agg},open(f'/tmp/sparse-grid-events-{wip}-{fp}-{lms}-{skip}-{advpen}.pkl','wb'))
