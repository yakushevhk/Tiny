# Isolated-command evaluation of the teacher-derived piece/phase posterior.
# For each heldout MSW instance: forced-align every vocabulary word's piece chain
# over the speech-trimmed segment with exact-cover duration-aware DP, rank by cost.
# Research-only diagnostic; compares teacher-derived rules against the DTW baseline
# on the same licensed speaker-disjoint heldout instances.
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
def build_lexicon(vocab):
 lexes={}
 for w in vocab:
  ff=forms(w)
  if not ff:continue
  lex=tt.build_canonical_trie([w],{w:ff[0]},per=3)
  lexes[w]=(lex,ff)
 return lexes
def align_instance(args):
 wavpath,vocab,lexes,postpath,durpath=args
 os.environ.setdefault('SPEECHNORM','1')
 pm=pickle.load(open(postpath,'rb'))
 phstats=pickle.load(open(durpath,'rb'))['phones']
 Z,_,_=piece_frontend.build_Z(wavpath)
 if len(Z)<8:return None
 P=posterior_scores(Z,pm)
 out={}
 for w in vocab:
  if w not in lexes:continue
  lex,ff=lexes[w]
  best=None
  for f in ff:
   lx=tt.build_canonical_trie([w],{w:f},per=3)
   emi,emap,free,Pp,ww=tt.posterior_trie_inputs(Z,lx,pm,0.0,True)
   phcost=np.zeros((lx['nstates'],49),dtype=np.float32)
   for si,p in enumerate(lx['center']):phcost[si]=robust_duration_cost_matrix([p],phstats,48,0.5,'q10','q80')[0]
   v=forced_duration_cost(emi,emap,lx,phcost,1.0)
   if best is None or v<best:best=v
  out[w]=best/max(1,len(Z))
 return out,len(Z)
def work(t):
 res=align_instance(t[:5])
 return t[5],t[6],res
def main():
 rows=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/results/msw-distinct50-boundary-shape-heldout-eval.json'))['rows']
 man={}
 for line in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-manifest.jsonl'):
  r=json.loads(line);man[r['id']]=r
 vocab=sorted(set(r['true'] for r in rows))
 lexes=build_lexicon(vocab)
 print('vocab',len(vocab),'encoded',len(lexes),flush=True)
 postpath=os.environ.get('POST','/tmp/cont-piecephaseblank-posterior-pca64-cw05-snorm-nogap-fh1-logtemp.pkl')
 durpath=os.environ.get('DURSTATS','/tmp/fleurs-piece-duration-stats-exactdur.pkl')
 tasks=[]
 for r in rows:
  m=man.get(r['id'])
  if not m:continue
  tasks.append((m['path'],vocab,lexes,postpath,durpath,r['id'],r['true']))
 from multiprocessing import Pool
 nproc=int(os.environ.get('NPROC','7'))
 with Pool(nproc) as pool:
  results=pool.map(work,tasks,chunksize=4)
 correct=0;total=0;rank1=0;topk=0;margins=[];outrows=[]
 for rid,true,res in results:
  if res is None:continue
  scores,nfr=res
  ranked=sorted(scores.items(),key=lambda kv:kv[1])
  total+=1
  pred=ranked[0][0]
  rank=[i for i,(w,v) in enumerate(ranked) if w==true]
  truerank=rank[0] if rank else 999
  if pred==true:correct+=1
  if truerank<5:topk+=1
  truescore=scores.get(true)
  bestwrong=min((v for w,v in scores.items() if w!=true),default=None)
  margin=(bestwrong-truescore) if truescore is not None and bestwrong is not None else None
  margins.append((margin,true==pred))
  outrows.append({'id':rid,'true':true,'pred':pred,'correct':pred==true,'truerank':truerank,'margin':margin,'frames':nfr,'truescore':truescore,'bestwrong':bestwrong})
 print('total',total,'top1 acc',round(correct/max(1,total),4),'top5',round(topk/max(1,total),4))
 mm=[m for m,c in margins if m is not None and c];mf=[m for m,c in margins if m is not None and not c]
 print('margin correct-pred mean',round(float(np.mean(mm)),3) if mm else None,'wrong-pred mean',round(float(np.mean(mf)),3) if mf else None)
 pickle.dump({'rows':outrows,'vocab':vocab},open('/tmp/isolated-piecepost-eval.pkl','wb'))
 print('saved /tmp/isolated-piecepost-eval.pkl')
if __name__=='__main__':main()
