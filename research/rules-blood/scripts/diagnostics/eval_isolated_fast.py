# Fast isolated-command evaluation: word-independent lexicon structures cached per worker,
# per-instance posterior computed once, per-word cost = column gather + numba forced DP.
import sys,os,json,pickle,numpy as np,importlib.util
sys.path.insert(0,'/tmp')
os.environ.setdefault('SPEECHNORM','1');os.environ.setdefault('PIECEFEAT','1')
import piece_frontend
import test_canonical_posterior_trie as tt
from test_posterior_scan_row0 import posterior_scores
from scanword_duration_explicit_lib import robust_duration_cost_matrix
from forced_duration_align_lib import forced_duration_cost
spec=importlib.util.spec_from_file_location('tok','/home/ubuntu/repos/Tiny/research/rules-blood/scripts/validate_tokenizer_roundtrip.py');tm=importlib.util.module_from_spec(spec);spec.loader.exec_module(tm)
inv,allpieces=tm.load();allowed=tm.russian_allowed(allpieces,inv['settings'])
def forms(w):
 out=[]
 for surface in (w,w[:1].upper()+w[1:]):
  ids=tm.encode_word(allpieces,allowed,surface)
  if ids:
   pp=[allpieces[i].casefold() for i in ids]
   if pp not in out:out.append(pp)
 return out
_PM=None;_PH=None;_CACHE={}
def wordprep(w):
 if w in _CACHE:return _CACHE[w]
 ff=forms(w);preps=[]
 names=list(_PM['names'])
 by={}
 for n in names:
  if '#p' in n:
   c,q=n.rsplit('#p',1);by.setdefault(c,[]).append((int(q),n))
 pi={p:i for i,p in enumerate(names)}
 for f in ff:
  lx=tt.build_canonical_trie([w],{w:f},per=3)
  nstates=lx['nstates']
  trie_nph=max(1,int(max(lx['phase']))+1)
  inds=[]
  for st,p in enumerate(lx['center']):
   pk=p.casefold();av=by.get(pk,[])
   if av:
    maxq=max(x[0] for x in av)
    q=int(round((float(lx['phase'][st])/max(1,trie_nph-1))*maxq))
    hit=min(av,key=lambda z:abs(z[0]-q))[1];inds.append(pi[hit])
   else:inds.append(-1)
  phcost=np.zeros((nstates,49),dtype=np.float32)
  for si,p in enumerate(lx['center']):phcost[si]=robust_duration_cost_matrix([p],_PH,48,0.5,'q10','q80')[0]
  preps.append((np.array(inds,dtype=np.int64),lx['pred'].astype(np.int64),lx['depth'].astype(np.int64),phcost,lx))
 _CACHE[w]=preps
 return preps
def align_instance(t):
 wavpath,vocab,postpath,durpath,rid,true=t
 global _PM,_PH
 if _PM is None:
  _PM=pickle.load(open(postpath,'rb'));_PH=pickle.load(open(durpath,'rb'))['phones']
 preps={w:wordprep(w) for w in vocab}
 Z,_,_=piece_frontend.build_Z(wavpath)
 if len(Z)<8:return rid,true,None
 P=posterior_scores(Z,_PM)
 T=len(Z)
 out={}
 for w in vocab:
  best=None
  for inds,pred,depth,phcost,lx in preps[w]:
   emiS=np.full((len(inds),T),30.0,dtype=np.float32)
   for si,ci in enumerate(inds):
    if ci>=0:emiS[si]=-P[:,ci]
   emap=np.arange(len(inds),dtype=np.int64)
   v=forced_duration_cost(emiS,emap,lx,phcost,1.0)
   if best is None or v<best:best=v
  out[w]=best/max(1,T)
 return rid,true,(out,T)
def main():
 rows=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/results/msw-distinct50-boundary-shape-heldout-eval.json'))['rows']
 man={}
 for line in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-manifest.jsonl'):
  r=json.loads(line);man[r['id']]=r
 vocab=sorted(set(r['true'] for r in rows))
 postpath=os.environ.get('POST','/tmp/cont-piecephaseblank-posterior-pca64-cw05-snorm-nogap-fh1-logtemp.pkl')
 durpath=os.environ.get('DURSTATS','/tmp/fleurs-piece-duration-stats-exactdur.pkl')
 tasks=[]
 for r in rows:
  m=man.get(r['id'])
  if not m:continue
  tasks.append((m['path'],vocab,postpath,durpath,r['id'],r['true']))
 print('tasks',len(tasks),flush=True)
 from multiprocessing import Pool
 with Pool(int(os.environ.get('NPROC','7'))) as pool:
  results=pool.map(align_instance,tasks,chunksize=2)
 correct=0;total=0;topk=0;outrows=[];mm=[];mf=[]
 for rid,true,res in results:
  if res is None:continue
  scores,nfr=res
  ranked=sorted(scores.items(),key=lambda kv:kv[1])
  total+=1;pred=ranked[0][0]
  truerank=[i for i,(w,v) in enumerate(ranked) if w==true][0]
  if pred==true:correct+=1
  if truerank<5:topk+=1
  ts=scores.get(true);bw=min((v for w,v in scores.items() if w!=true),default=None)
  margin=(bw-ts) if ts is not None and bw is not None else None
  if margin is not None:(mm if pred==true else mf).append(margin)
  outrows.append({'id':rid,'true':true,'pred':pred,'correct':pred==true,'truerank':truerank,'margin':margin,'frames':nfr})
 print('total',total,'top1',round(correct/max(1,total),4),'top5',round(topk/max(1,total),4))
 print('margin correct-pred mean',round(float(np.mean(mm)),3) if mm else None,'wrong-pred mean',round(float(np.mean(mf)),3) if mf else None)
 pickle.dump({'rows':outrows,'vocab':vocab},open('/tmp/isolated-piecepost-eval.pkl','wb'))
 print('saved')
if __name__=='__main__':main()
