# Minimal-pair binary discrimination: does feature resolution (26-band log-mel vs 13 compressed
# cepstra) change nearest-neighbor DTW accuracy on the dominant 100-word failure mode?
# Speaker-disjoint: train templates from train split, test on validation split.
import sys,json,numpy as np,os,pickle
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from msc_features import frames_from_pcm,frames_mel_from_pcm
from build_rule_artifacts import readwav
from numba import njit
from multiprocessing import Pool
sys.path.insert(0,'/tmp')
from eval_isolated_template import dtw_cost

def speech_seg(feat,rel=1e-9,pad=6,q=0.98):
 e=feat[:,-2] if feat.shape[1]!=15 else feat[:,13]
 ref=float(np.quantile(e,q));ids=np.where(e>=ref+np.log(rel))[0]
 if len(ids)==0:return feat
 a=max(0,int(ids[0])-pad);b=min(len(feat),int(ids[-1])+pad+1)
 return feat[a:b]

def feat_cep(x):
 f=frames_from_pcm(x);f=speech_seg(f)
 # speech-anchored normalize cepstra like speechnorm
 e0=frames_from_pcm(x)[:,13];tr=frames_from_pcm(x)
 ee=tr[:,13];thr=np.quantile(ee,0.6);am=ee>=thr
 cep=tr[:,:13];mu=cep[am].mean(0);sd=cep[am].std(0)+1e-6
 base=(cep-mu)/sd
 f2=speech_seg(np.concatenate([base,tr[:,13:]],axis=1))
 return f2[:,:13].astype(np.float32)

def feat_mel(x):
 tr=frames_mel_from_pcm(x)
 ee=tr[:,26];thr=np.quantile(ee,0.6);am=ee>=thr
 mel=tr[:,:26];mu=mel[am].mean(0);sd=mel[am].std(0)+1e-6
 base=(mel-mu)/sd
 f2=speech_seg(np.concatenate([base,tr[:,26:]],axis=1))
 return f2[:,:26].astype(np.float32)

def load(featfn):
 rows=[json.loads(l) for l in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')]
 data={}
 for r in rows:
  if r['label'] not in PAIRS_FLAT:continue
  try:data.setdefault((r['split'],r['label']),[]).append((r['id'],featfn(readwav(r['path']))))
  except Exception:pass
 return data

PAIRS=[('был','было'),('который','которые'),('эта','это'),('наша','нашей'),('была','было'),('быть','будет')]
PAIRS_FLAT=sorted(set(w for p in PAIRS for w in p))

def classify(args):
 featname,data=args
 out={}
 for a,b in PAIRS:
  trs=[];tes=[]
  for lbl,sp,want in ((a,'train',True),(b,'train',True),(a,'validation',False),(b,'validation',False)):
   for rid,F in data.get((sp,lbl),[]):
    (trs if want else tes).append((lbl,F))
  if not trs or not tes:out[(a,b)]=None;continue
  correct=0;total=0
  for true,F in tes:
   best=None;bl=None
   for lbl,T in trs:
    v=dtw_cost(T,F,8.0)
    if best is None or v<best:best=v;bl=lbl
   total+=1;correct+=int(bl==true)
  out[(a,b)]=(correct,total)
 return out

def main():
 print('extracting cep features',flush=True)
 dcep=load(feat_cep)
 print('extracting mel features',flush=True)
 dmel=load(feat_mel)
 pickle.dump({'cep':{k:[(i,f.astype(np.float16)) for i,f in v] for k,v in dcep.items()},'mel':{k:[(i,f.astype(np.float16)) for i,f in v] for k,v in dmel.items()}},open('/tmp/minpair-cache.pkl','wb'))
 for name,d in (('cepstra13',dcep),('mel26',dmel)):
  res=classify((name,d))
  tott=0;totc=0
  for pair,r in res.items():
   if r:print(name,pair,f"{r[0]}/{r[1]}",round(r[0]/r[1],3));tott+=r[1];totc+=r[0]
  print(name,'TOTAL',round(totc/max(1,tott),3),totc,'/',tott)
if __name__=='__main__':main()
