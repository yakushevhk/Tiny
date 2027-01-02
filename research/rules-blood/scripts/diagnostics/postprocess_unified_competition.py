# Unified duration/LM/broad-competition cascade evaluation for continuous target spotting.
# Validation-only research diagnostic: recall lattice -> local acoustic scans ->
# explicit duration adjustment -> same-context LM competitor comparison -> NMS.
import pickle,glob,json,os,collections,numpy as np
TAG=os.environ.get('OUTTAG','broad20full');BTAG=os.environ.get('BEAMTAG','full20idx')
targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
lm=np.load('/tmp/ruwiki-sparse-lm-top20000-alpha3.npz',allow_pickle=True)
vocab=[str(x) for x in lm['vocab'].tolist()];vi={w:i for i,w in enumerate(vocab)}
pmf=pickle.load(open('/tmp/fleurs-phone-backoff-blanksplit22-mix16.pkl','rb'));vocab2=vocab+['<ph_'+p+'>' for p in pmf['phones']]
V=len(vocab);la=np.log(float(lm['alpha']))
keys=lm['edge_prev'].astype(np.int64)*V+lm['edge_next'].astype(np.int64)
order=np.argsort(keys,kind='stable');skeys=keys[order];scost=lm['edge_cost'][order].astype(np.float32)
def paircost(a,b):
 if a not in vi or b not in vi:return 25.0
 k=vi[a]*V+vi[b];z=np.searchsorted(skeys,k)
 if z<len(skeys) and skeys[z]==k:return float(scost[z])
 ia,ib=vi[a],vi[b]
 return float(lm['rowconst'][ia]-la-np.log(lm['up'][ib]))
def inter(z,q):return max(0,min(z['finish'],q['finish'])-max(z['start'],q['start'])+1)
def ovfrac(z,q):return inter(z,q)/max(1,min(z['finish']-z['start']+1,q['finish']-q['start']+1))
def overlap_scan(z,q):
 ii=inter(z,q);ovt=ii/max(1,z['finish']-z['start']+1);ova=ii/max(1,q['finish']-q['start']+1)
 return ovt>=0.35 or ova>=0.5
def nms(acc):
 out=[]
 for z in sorted(acc,key=lambda q:-q['finalscore']):
  if all(z['ii']!=q['ii'] or ovfrac(z,q)<0.3 for q in out):out.append(z)
 return out
byrow=collections.defaultdict(list);refs={};bev={}
for p in sorted(glob.glob(f'/tmp/lattice-{TAG}-[0-9]*.pkl')):
 ii=int(p.rsplit('-',1)[1].split('.')[0])
 for z in pickle.load(open(p,'rb')):z['ii']=ii;byrow[ii].append(z)
meta_path=f'/tmp/beammeta-{BTAG}.pkl'
if os.path.exists(meta_path):
 meta=pickle.load(open(meta_path,'rb'))
 for ii,x in meta.items():
  refs[ii]=x.get('refs',[])
  bev[ii]=[(w,a,b) for w,a,b in x.get('events',[]) if not w.startswith('<ph_')]
else:
 for p in sorted(glob.glob(f'/tmp/beam-config-{BTAG}*.pkl')):
  import re
  m=re.match(r'/tmp/beam-config-'+re.escape(BTAG)+r'(\d+)-',p)
  if not m:continue
  ii=int(m.group(1));x=pickle.load(open(p,'rb'));refs[ii]=x.get('refs',[])
  ev=[]
  for w,a,b in x.get('events',[]):
   ww=vocab2[w]
   if not ww.startswith('<ph_'):ev.append((ww,a,b))
  bev[ii]=ev
def context_for(z,qword=None):
 # Prefer immediate sequence neighbors of the same recall-beam target event when present.
 events=bev.get(z['ii'],[]);seqpos=None
 for k,q in enumerate(events):
  if q[0]==z['word'] and abs(q[1]-z['start'])<=12:seqpos=k;break
 if seqpos is not None:
  left=events[seqpos-1] if seqpos>0 else None;right=events[seqpos+1] if seqpos+1<len(events) else None
 else:
  # fallback: insert the candidate at its center in the recall-beam word sequence.
  # Overlapping output words are competing explanations, not context; the nearest
  # completed predecessor is still valid causal context even if scan boundaries overlap it.
  center=(z['start']+z['finish'])/2.0
  before=[q for q in events if q[2]<center]
  after=[q for q in events if q[1]>center]
  left=max(before,key=lambda q:q[2],default=None);right=min(after,key=lambda q:q[1],default=None)
 return left,right
def lmcost(word,left,right):
 return paircost(left[0],word) if left else 0.0
trows=[]
for ii,rr in byrow.items():
 for z in rr:
  if z['word'] not in targets:continue
  left,right=context_for(z)
  z['left']=left[0] if left else '<bos>';z['right']=right[0] if right else '<eos>';z['lmcost']=lmcost(z['word'],left,right)
  z['comp']=[]
  for q in rr:
   if q['word'] in targets or not overlap_scan(z,q):continue
   # Competitors are scored in the same local sequence context. This is the key
   # distinction from a global LM bonus: implausible long antiwords are penalized.
   q['lmcost_local']=lmcost(q['word'],left,right)
   z['comp'].append(q)
  trows.append(z)
print('rows',len(byrow),'targetcand',len(trows),'strictgood',sum(z['good'] for z in trows),'refs',sum(len(refs.get(i,[])) for i in refs))
best=[]
for dl in [0,1,2,4]:
 for beta in [0,1,2,3]:
  for z in trows:
   z['finalscore']=z['score']-dl*z['durz']
   z['lmscore']=z['finalscore']-beta*z['lmcost']
   if z['comp']:
    aa=max(z['comp'],key=lambda q:q['score']-dl*q['durz']-beta*q.get('lmcost_local',0.0))
    z['antiscore2']=aa['score']-dl*aa['durz']-beta*aa.get('lmcost_local',0.0);z['anti2']=aa['word']
   else:z['antiscore2']=-999.0;z['anti2']=None
   z['margin2']=z['lmscore']-z['antiscore2']
  for th in [-30,-20,-10,0,10,20]:
   for mar in [-10,0,10,20]:
    acc=nms([z for z in trows if z['finalscore']>=th and z['margin2']>=mar])
    tp=sum(z['good'] for z in acc);fp=sum(not z['good'] for z in acc)
    neg=sorted(set(z['ii'] for z in acc if z['ii']>=78 and not refs.get(z['ii'])))
    hitrefs=set()
    for z in acc:
     if z['good']:
      for k,(rw,ra,rb) in enumerate(refs.get(z['ii'],[])):
       if rw==z['word'] and max(0,min(z['finish'],rb)-max(z['start'],ra)+1)/max(1,min(z['finish']-z['start']+1,rb-ra+1))>=0.3:hitrefs.add((z['ii'],k))
    posrows=sorted(set(z['ii'] for z in acc if z['good']))
    row=(tp,fp,-len(neg),len(hitrefs),len(posrows),dl,beta,th,mar,len(acc),neg)
    best.append(row)
    print('cfg dl',dl,'beta',beta,'th',th,'mar',mar,'n',len(acc),'tpfp',tp,fp,'refhit',len(hitrefs),'posrows',len(posrows),'negfa',len(neg),neg)
print('BEST tp fp -negfa refhit posrows dl beta th mar n neg')
for row in sorted(best,key=lambda r:(-r[0],r[1],-r[2],-r[3],-r[4]))[:15]:print('BESTROW',row)
pickle.dump(trows,open(f'/tmp/lattice-{TAG}-unifiedcomp.pkl','wb'))
