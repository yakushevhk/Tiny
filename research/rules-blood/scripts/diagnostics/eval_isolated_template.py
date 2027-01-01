# Isolated-command evaluation of teacher-aligned compositional piece-trajectory templates.
# Word template = concatenation of piece mean-trajectory templates (compositional,
# teacher-derived units shared across the vocabulary). Matching = DTW in normalized
# base-feature space over the speech-trimmed segment. Research-only diagnostic.
import sys,os,json,pickle,numpy as np,importlib.util
sys.path.insert(0,'/tmp')
os.environ.setdefault('SPEECHNORM','1')
import piece_frontend
spec=importlib.util.spec_from_file_location('tok','/home/ubuntu/repos/Tiny/research/rules-blood/scripts/validate_tokenizer_roundtrip.py');tm=importlib.util.module_from_spec(spec);spec.loader.exec_module(tm)
inv,allpieces=tm.load();allowed=tm.russian_allowed(allpieces,inv['settings'])
from numba import njit

@njit(cache=True)
def dtw_cost(tmplt,seg,band):
 # full-coverage DTW, cost normalized per template frame; band = sakoe-chiba half-width ratio slack
 nt=len(tmplt);ns=len(seg);INF=1e30
 D=np.full((nt+1,ns+1),INF,dtype=np.float32)
 D[0,0]=0.0
 slack=int(band)+int(abs(ns-nt))+2
 for i in range(1,nt+1):
  lo=max(1,int(i*ns/max(1,nt))-slack);hi=min(ns,int(i*ns/max(1,nt))+slack)
  for j in range(lo,hi+1):
   d=0.0
   for k in range(tmplt.shape[1]):
    dd=tmplt[i-1,k]-seg[j-1,k];d+=dd*dd
   d=np.sqrt(d)
   v=D[i-1,j]
   if D[i,j-1]<v:v=D[i,j-1]
   if D[i-1,j-1]<v:v=D[i-1,j-1]
   D[i,j]=v+d
 return float(D[nt,ns])/float(nt)

def forms(w):
 out=[]
 for surface in (w,w[:1].upper()+w[1:]):
  ids=tm.encode_word(allpieces,allowed,surface)
  if ids:
   pp=[allpieces[i].casefold() for i in ids]
   if pp not in out:out.append(pp)
 return out

_T=None
def prep(vocab,tpath):
 global _T
 if _T is None:_T=pickle.load(open(tpath,'rb'))['templates']
 wt={};missing={}
 for w in vocab:
  ff=forms(w)
  if not ff:continue
  best=None
  for f in ff:
   parts=[];miss=[]
   for p in f:
    t=_T.get(p)
    if t is None:miss.append(p)
    else:parts.append(t['template'])
   if miss:
    missing[w]=miss;continue
   cat=np.concatenate(parts,axis=0)
   if best is None or len(cat)<len(best):best=cat
  if best is not None:wt[w]=best
 return wt,missing

def align_instance(t):
 wavpath,vocab,tpath,rid,true=t
 wt,missing=prep(vocab,tpath)
 base,_,_=piece_frontend.uv_detail(piece_frontend.readwav(wavpath))
 if len(base)<6:return rid,true,None
 seg=base.astype(np.float32)
 out={}
 for w,tp in wt.items():
  out[w]=dtw_cost(tp,seg,float(os.environ.get('DTWBAND','8')))
 return rid,true,(out,len(seg))

def main():
 rows=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/results/msw-distinct50-boundary-shape-heldout-eval.json'))['rows']
 man={}
 for line in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-manifest.jsonl'):
  r=json.loads(line);man[r['id']]=r
 vocab=sorted(set(r['true'] for r in rows))
 tpath=os.environ.get('TEMPLATES','/tmp/piece-trajectory-templates.pkl')
 wt,missing=prep(vocab,tpath)
 print('vocab',len(vocab),'with-templates',len(wt),'missing-words',len(missing),flush=True)
 tasks=[]
 for r in rows:
  m=man.get(r['id'])
  if not m:continue
  tasks.append((m['path'],vocab,tpath,r['id'],r['true']))
 from multiprocessing import Pool
 with Pool(int(os.environ.get('NPROC','7'))) as pool:
  results=pool.map(align_instance,tasks,chunksize=4)
 correct=0;total=0;topk=0;outrows=[];mm=[];mf=[]
 for rid,true,res in results:
  if res is None:continue
  scores,nfr=res
  if true not in scores:continue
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
 pickle.dump({'rows':outrows,'vocab':vocab},open('/tmp/isolated-template-eval.pkl','wb'))
 print('saved')
if __name__=='__main__':main()
