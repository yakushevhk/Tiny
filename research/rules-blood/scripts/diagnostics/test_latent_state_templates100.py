# Teacher-guided latent-state compositional DTW experiment.
# Offline: cluster teacher encoder hidden frames into discrete latent acoustic states, align those states
# to non-neural DSP frames, and derive explicit state prototypes/lexicon sequences.
# Runtime-evaluated recognition uses only waveform-derived MFCC features and finite DTW rules.
import sys,json,numpy as np,time,os,collections,pickle
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_teacher_rules as TM
import build_teacher_rules as B
from build_rule_artifacts import dba,readwav
from sklearn.cluster import MiniBatchKMeans
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl');byid={x['id']:x for x in rows}
TRACE='/tmp/msw-teacher-traces-msw100-train80-activations/beam1/train80'
def loadrow(x,offset=-22.0):
 fp=f'{TRACE}/{x["id"]}.final.json';hp=f'{TRACE}/{x["id"]}-encoder_output.f32bin'
 if not os.path.exists(fp) or not os.path.exists(hp):return None
 meta=json.load(open(fp));h=np.fromfile(hp,dtype=np.float32).reshape((-1,512))
 ev=[e for e in meta.get('forced_events',[]) if not e.get('blank')]
 aa=max(0,min(int(e['frame']) for e in ev)-1) if ev else 0;bb=min(len(h),max(int(e['frame'])+max(1,int(e.get('duration',1))) for e in ev)+2) if ev else len(h)
 base,a,btrim=TM.uv_detail_loose_energy(readwav(x['path']))
 return {'row':x,'h':h[aa:bb],'base':base,'trim':a,'q0':aa,'offset':offset}
def collapse(z):
 out=[]
 for q in z:
  if not out or out[-1]!=q:out.append(int(q))
 return out
t0=time.time();train=[x for x in rows if x['split']=='train'];data=[z for z in (loadrow(x) for x in train) if z]
print('loaded traces',len(data),'sec',time.time()-t0,flush=True)
validx=[i for i,x in enumerate(rows) if x['split']=='validation'];vfeats=[TM.uv_detail_loose_energy(readwav(rows[i]['path']))[0] for i in validx]
allh=np.concatenate([z['h'] for z in data],0);print('hidden frames',allh.shape,'sec',time.time()-t0,flush=True)
labels=sorted(set(x['label'] for x in rows))
for K in [32,64,128]:
 km=MiniBatchKMeans(n_clusters=K,random_state=0,batch_size=4096,max_iter=200).fit(allh)
 units=collections.defaultdict(list);seqs=collections.defaultdict(list)
 for z in data:
  cl=km.predict(z['h']);seq=collapse(cl);seqs[z['row']['label']].append(seq)
  # map output-frame runs to 10ms DSP feature spans; trim-relative mapping mirrors rule extraction
  runs=[];st=0
  for i in range(1,len(cl)+1):
   if i==len(cl) or cl[i]!=cl[st]:runs.append((int(cl[st]),st,i));st=i
  for c,q0,q1 in runs:
   fa=int(round((z['q0']+q0)*4+z['offset']-z['trim']));fb=int(round((z['q0']+q1)*4+z['offset']-z['trim']))
   fa=max(0,min(len(z['base'])-1,fa));fb=max(fa+1,min(len(z['base']),fb))
   if fb-fa>=2:units[c].append(z['base'][fa:fb])
 protos={}
 for c in range(K):
  xs=units.get(c,[])
  if len(xs)>=2:protos[c]=dba(xs,iters=3)
 print('K',K,'states with prototypes',len(protos),'sec',time.time()-t0,flush=True)
 for nvar in [1,3]:
  templates=[];missing=0
  for lab in labels:
   variants=[]
   for seq,cnt in collections.Counter(tuple(x) for x in seqs[lab]).most_common(nvar):
    if all(c in protos for c in seq):variants.append(np.concatenate([protos[c] for c in seq],0))
   if not variants:missing+=1;continue
   templates.append({'label':lab,'frames':variants[0],'variants':variants})
  ev,labs,S=SM.evaluate(rows,{rows[i]['id']:vfeats[j] for j,i in enumerate(validx)},templates,'validation') if False else (None,None,None)
  # SM.evaluate expects rows-aligned feature list; construct in original row order with validation entries only unused elsewhere
  feats=[None]*len(rows)
  for j,i in enumerate(validx):feats[i]=vfeats[j]
  ev,labs,S=SM.evaluate(rows,feats,templates,'validation')
  acc=sum(x['correct'] for x in ev)/len(ev);top5=sum(x['true'] in [labs[j] for j in np.argsort(S[k])[:5]] for k,x in enumerate(ev))/len(ev)
  print('K',K,'nvar',nvar,'acc',acc,'top5',top5,'missing',missing,'sec',time.time()-t0,flush=True)
  np.savez(f'/tmp/msw100-latent-state-K{K}-v{nvar}.npz',S=S,labs=np.array(labs),true=np.array([x['true'] for x in ev]))
 pickle.dump({'units':{k:[x.shape for x in v] for k,v in units.items()},'seqs':seqs},open(f'/tmp/msw100-latent-state-K{K}-debug.pkl','wb'))
