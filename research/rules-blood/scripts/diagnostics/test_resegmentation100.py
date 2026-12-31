# Validation-only experiment: explicit segmental re-alignment/re-estimation.
# Teacher supplies initial symbolic units/order/boundaries; subsequent alignment is deterministic DP.
import sys,json,numpy as np,time,pickle,collections
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_teacher_rules as TM
import build_msw_speech_rules as SM
from build_rule_artifacts import readwav,dba
from build_segmental_verifier_artifact import resample
from concurrent.futures import ProcessPoolExecutor
rawunits,lex0=pickle.load(open('/tmp/msw100-rawunits-cache.pkl','rb'))
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl');byid={x['id']:x for x in rows}
keys=sorted(rawunits);keyi={k:i for i,k in enumerate(keys)}
def canonical_model(units):
 protos=[];dm=[];ds=[]
 for key in keys:
  xs=units.get(key,[]);st=np.stack([resample(z['frames']) for z in xs]);protos.append(st.mean(0))
  lens=np.array([len(z['frames']) for z in xs],float);dm.append(float(lens.mean()));ds.append(float(lens.std()+1))
 return np.array(protos),np.array(dm),np.array(ds)
protos,dm,ds=canonical_model(rawunits)
labelseq={};labelkeys={}
for lab,x in sorted(lex0.items()):
 base=[p.casefold() for p in x['unit_names']];kk=[(base[i-1] if i else '<w>')+'|'+base[i]+'|'+(base[i+1] if i+1<len(base) else '</w>') for i in range(len(base))]
 if all(k in keyi for k in kk):labelseq[lab]=[keyi[k] for k in kk];labelkeys[lab]=kk
print('initial model units',len(keys),'sec0',flush=True)
def unit_cost(frames,start,end,proto):
 L=end-start
 if L<=0:return 1e9
 if L==1:return ((frames[start]-proto[0])**2).mean()
 pos=np.linspace(0,L-1,len(proto));lo=np.floor(pos).astype(int);hi=np.minimum(lo+1,L-1);fr=pos-lo
 x=frames[start+lo]*(1-fr[:,None])+frames[start+hi]*fr[:,None]
 return ((x-proto)**2).mean()
def align_row(job):
 ri,lab,path,protos,dm,ds,seq = job
 frames,a,b=TM.uv_detail_loose_energy(readwav(path));T=len(frames);U=len(seq);dp=np.full((U+1,T+1),1e18);ch=np.zeros((U+1,T+1),dtype=np.uint8);dp[0,0]=0
 for ui,ux in enumerate(seq,1):
  proto=protos[ux];mean=dm[ux];sd=ds[ux];lo=max(1,int(np.floor(mean-2*sd)));hi=int(np.ceil(mean+2*sd))+1
  for t in range(1,T+1):
   best=1e18;bd=0
   for dur in range(lo,min(hi,t)+1):
    p=t-dur;prev=dp[ui-1,p]
    if prev<1e17:
     c=unit_cost(frames,p,t,proto);dz=(dur-mean)/sd;tot=prev+c+.3*dz*dz
     if tot<best:best=tot;bd=dur
   dp[ui,t]=best;ch[ui,t]=bd
 if dp[U,T]>1e17:return None
 bounds=[];u=U;t=T
 while u>0:
  d=int(ch[u,t])
  if d<=0:return None
  bounds.append((t-d,t));t-=d;u-=1
 bounds=bounds[::-1]
 return ri,lab,bounds,len(frames)
def score(frames,seq,protos,dm,ds):
 T=len(frames);U=len(seq);dp=np.full((U+1,T+1),1e18);dp[0,0]=0
 for ui,ux in enumerate(seq,1):
  proto=protos[ux];mean=dm[ux];sd=ds[ux];lo=max(1,int(np.floor(mean-2*sd)));hi=int(np.ceil(mean+2*sd))+1
  for t in range(1,T+1):
   best=1e18
   for dur in range(lo,min(hi,t)+1):
    p=t-dur;prev=dp[ui-1,p]
    if prev<1e17:
     c=unit_cost(frames,p,t,proto);dz=(dur-mean)/sd;tot=prev+c+.3*dz*dz
     if tot<best:best=tot
   dp[ui,t]=best
 return dp[U,T]/U
def eval_hard(protos,dm,ds,n=100):
 z=np.load('/tmp/msw100-validation-score-matrices.npz',allow_pickle=True);Ss=z['Ss'];St=z['St'];labs=[str(x) for x in z['labs']];true=[str(x) for x in z['true']];ids=[str(x) for x in z['ids']]
 cc=collections.Counter();pickc=0;hybc=0
 for ri in range(n):
  row=byid[ids[ri]];f,a,b=TM.uv_detail_loose_energy(readwav(row['path']))
  Zs=(Ss[ri]-Ss[ri].mean())/(Ss[ri].std()+1e-9);Zt=(St[ri]-St[ri].mean())/(St[ri].std()+1e-9);Z=.7*Zs+.3*Zt;cand=np.argsort(Z)[:5]
  ss=[]
  for ci in cand:ss.append(score(f,labelseq[labs[ci]],protos,dm,ds))
  pick=int(np.argmin(ss));pickc+=labs[cand[pick]]==true[ri];hybc+=labs[cand[0]]==true[ri]
  if true[ri] in [labs[x] for x in cand]:
   ti=[labs[x] for x in cand].index(true[ri]);ranks=sorted(range(5),key=lambda j:ss[j]);cc[ranks.index(ti)+1]+=1
 return pickc,hybc,cc
print('initial hard eval',eval_hard(protos,dm,ds),flush=True)
# training rows for resegmentation
trainrows=[x for x in rows if x['split']=='train' and x['label'] in labelseq]
curunits=rawunits
for iteration in [1,2]:
 jobs=[]
 for ri,r in enumerate(trainrows):jobs.append((ri,r['label'],r['path'],protos,dm,ds,labelseq[r['label']]))
 t0=time.time();outs=[]
 with ProcessPoolExecutor(max_workers=8) as ex:
  for z in ex.map(align_row,jobs,chunksize=20):
   if z is not None:outs.append(z)
 print('iter',iteration,'aligned',len(outs),'of',len(jobs),'sec',time.time()-t0,flush=True)
 newunits={}
 idtorow={x['id']:x for x in rows}
 for ri,lab,bounds,T in outs:
  r=trainrows[ri];frames,a,b=TM.uv_detail_loose_energy(readwav(r['path']));seq=labelseq[lab];kk=labelkeys[lab]
  for ux,(s,e) in zip(seq,bounds):
   if e>s:newunits.setdefault(keys[ux],[]).append({'frames':frames[s:e],'row':r['id']})
 # only retain keys with enough examples; fallback initial for missing
 merged={}
 for key in keys:
  xs=newunits.get(key,[])
  if len(xs)>=5:merged[key]=xs
  else:merged[key]=curunits.get(key,[])
 curunits=merged;protos,dm,ds=canonical_model(curunits)
 print('iter',iteration,'hard eval',eval_hard(protos,dm,ds),'duration mean range',float(dm.min()),float(dm.max()),flush=True)
# compose canonical lexicon and evaluate whole-word DTW validation
templates=[]
for lab,seq in labelseq.items():
 frames=np.concatenate([protos[ux] for ux in seq],axis=0);templates.append({'label':lab,'frames':frames})
# evaluation features are same uv detail 15d
validx=[i for i,x in enumerate(rows) if x['split']=='validation'];feats=[]
for i in validx:feats.append(TM.uv_detail_loose_energy(readwav(rows[i]['path']))[0])
# use numba through SM.evaluate compatibility (templates dict frames)
ev,labs,S=SM.evaluate(rows,feats,templates,'validation') if False else (None,[x['label'] for x in templates],None)
# custom simple use SM.evaluate expects row indices? skip compatibility: use dtw matrix
from dtw_numba import dtw_matrix,pack
X,L=pack(feats,maxlen=120);T,TL=pack([x['frames'] for x in templates],maxlen=160);D=dtw_matrix(X,L,T,TL)
pred=np.argmin(D,1);true=[rows[i]['label'] for i in validx];acc=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);top5=sum(true[i] in [labs[x] for x in np.argsort(D[i])[:5]] for i in range(len(true)))/len(true)
print('canonical reseg wholeword validation',acc,'top5',top5,flush=True)
pickle.dump({'keys':keys,'protos':protos,'dm':dm,'ds':ds,'labelseq':labelseq,'labelkeys':labelkeys},open('/tmp/msw100-resegmented-canonical.pkl','wb'))
