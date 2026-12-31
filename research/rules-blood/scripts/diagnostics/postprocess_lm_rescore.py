# Postprocess lattice verifier candidates with explicit sparse bigram context extracted
# from the broad beam lattice. This is validation-development analysis only.
import pickle,glob,os,collections,sys
import numpy as np
TAG=os.environ.get('OUTTAG','durfullsc05');BEAMTAG=os.environ.get('BEAMTAG','nbp20fullnt')
def vocab_targetctx_phone():
 lm=dict(np.load('/tmp/ruwiki-sparse-lm-top10000-alpha3.npz'));oldv=list(map(str,lm['vocab']));cx=set(pickle.load(open('/tmp/target-context-v1.pkl','rb'))['context'])
 keep=[i for i,w in enumerate(oldv) if w in cx];vocab=[oldv[i] for i in keep]
 pmf2=pickle.load(open('/tmp/fleurs-phone-backoff-blanksplit22-mix16.pkl','rb'))
 return vocab+['<ph_'+ph+'>' for ph in pmf2['phones']]
vocab=vocab_targetctx_phone();lmz=np.load('/tmp/ruwiki-sparse-lm-top10000-alpha3.npz');lmv={str(w):i for i,w in enumerate(lmz['vocab'])}
edge={}
for a,b,c in zip(lmz['edge_prev'],lmz['edge_next'],lmz['edge_cost']):edge[(int(a),int(b))]=float(c)
def paircost(a,b,missing=12.0):
 ia=lmv.get(a);ib=lmv.get(b)
 if ia is None or ib is None:return missing
 return edge.get((ia,ib),missing)
def ctxwords(en,a,b,K=10):
 out={}
 for t in range(max(0,int(a)),min(en.shape[0],int(b)+1)):
  ids=np.argsort(en[t])[:K]
  for rank,idx in enumerate(ids):
   w=vocab[int(idx)]
   if w.startswith('<ph_') or not np.isfinite(en[t,idx]):continue
   val=(rank,t,float(en[t,idx]))
   if w not in out or rank<out[w][0]:out[w]=val
 return out
rows=[]
for p in sorted(glob.glob(f'/tmp/lattice-{TAG}-[0-9]*.pkl'),key=lambda x:int(x.rsplit('-',1)[1].split('.')[0])):
 ii=int(p.rsplit('-',1)[1].split('.')[0]);zz=pickle.load(open(p,'rb'))
 fs=glob.glob(f'/tmp/beam-config-{BEAMTAG}{ii}-*.pkl')
 if not fs or not zz:continue
 beam=pickle.load(open(fs[0],'rb'));en=np.asarray(beam['endnow'])
 for z in zz:
  pred=ctxwords(en,z['start']-25,z['start']+2,K=10);succ=ctxwords(en,z['finish']+4,z['finish']+35,K=10)
  w=z['word']
  # Explicit bigram cost plus a small penalty for poor lattice rank. Missing edge is a
  # high but finite cost; context evidence is permissive because exact word starts are
  # unavailable in endnow and scan boundaries are approximate.
  lc=[];rc=[]
  for c,(rank,t,sc) in pred.items():lc.append((paircost(c,w)+0.15*rank,c,rank,t))
  for c,(rank,t,sc) in succ.items():rc.append((paircost(w,c)+0.15*rank,c,rank,t))
  lc.sort();rc.sort()
  z['left']=(lc[0] if lc else None);z['right']=(rc[0] if rc else None)
  z['lmcost']=(lc[0][0] if lc else 12.0)+(rc[0][0] if rc else 12.0)
  z['lmreward']=24.0-z['lmcost']
  rows.append(z)
print('loaded',len(rows),'rows',len(set(z['ii'] for z in rows)))
refs_by={}
for z in rows:
 if z['ii'] not in refs_by:
  fs=glob.glob(f"/tmp/beam-config-{BEAMTAG}{z['ii']}-*.pkl");refs_by[z['ii']]=pickle.load(open(fs[0],'rb'))['refs'] if fs else []
def ov(a,b,c,d):return max(0,min(b,d)-max(a,c)+1)/max(1,min(b-a+1,d-c+1))
def nms(rr,key,th):
 rr=sorted([z for z in rr if key(z)>=th],key=lambda z:-key(z));keep=[]
 for z in rr:
  if all(ov(z['start'],z['finish'],q['start'],q['finish'])<0.2 for q in keep):keep.append(z)
 return keep
by=collections.defaultdict(list)
for z in rows:by[z['ii']].append(z)
# row0 diagnostic morphology
for z in rows:
 if z['ii']==0 and z['word'] in ('что','чтобы','этот','эта','это','этом','эту'):
  print('DIAG',z['word'],round(z['score'],2),'durz',round(z['durz'],2),'iv',z['start'],z['finish'],'good',z['good'],'L',z['left'],'R',z['right'],'lmrew',round(z['lmreward'],2))
for beta in [0,0.5,1,2]:
 for lam in [0,20,50]:
  for th in [5,10,15,20]:
   key=lambda z:z['score']-lam*z['durz']+beta*z['lmreward']
   keep=[]
   for ii,rr in by.items():keep.extend(nms(rr,key,th))
   tp=sum(z['good'] for z in keep);fp=sum(not z['good'] for z in keep)
   trans_tp=sum(any(z['word']==w for w,a,b in refs_by.get(z['ii'],[])) for z in keep)
   print('CFG beta',beta,'lam',lam,'th',th,'n',len(keep),'strictTPFP',tp,fp,'transTP',trans_tp,flush=True)
pickle.dump(rows,open(f'/tmp/lattice-{TAG}-lmrows.pkl','wb'))
