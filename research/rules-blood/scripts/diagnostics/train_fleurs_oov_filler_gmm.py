# Train explicit filler/OOV Gaussian mixtures from continuous FLEURS speech while excluding
# frames aligned to the closed 100-word target lexicon and excluding all isolated command audio.
# This corrects the earlier anti-experimental mistake of putting target-word frames into filler training.
import sys,json,pickle,time
from pathlib import Path
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
from build_rule_artifacts import readwav
from build_fleurs_phone_rules import piece_groups
from sklearn.mixture import GaussianMixture
TRACE=Path('/tmp/tiny-fleurs-teacher-traces/beam1/train')
lex=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
def ctx6(base):
 pad=np.pad(base,((6,6),(0,0)),mode='edge')
 return np.stack([np.concatenate([pad[i+j] for j in range(13)]) for i in range(len(base))],axis=0).astype(np.float32)
def one(r):
 try:
  x=json.load(open(Path(r['prefix']+'.final.json')));ev=[z for z in x.get('forced_events',[]) if not z.get('blank')];pieces=[z.get('piece','') for z in ev];groups=piece_groups(pieces);orth=[''.join(p.replace('▁','') for p in pieces[a:b]).casefold() for a,b in groups];words=r['normalized_text'].split()
  pcm=readwav(r['path']);base,trim_a,trim_b=B.uv_detail(pcm,'uv','cep-energy',trim_rel=0.02,trim_pad=6);Z=ctx6(base)
  if len(words)!=len(orth) or any(a!=b for a,b in zip(words,orth)):return Z
  # Forced piece transition intervals. Exclude target-word pieces plus one encoder frame
  # of context on each side to reduce target leakage through inaccurate boundaries.
  segs=[];prev=0
  for e in ev:
   end=int(e['frame'])+1;segs.append((prev,end));prev=end
  mask=np.ones(len(Z),dtype=bool)
  for wi,(ga,gb) in enumerate(groups):
   if words[wi] not in lex:continue
   ea=segs[ga][0];eb=segs[gb-1][1]
   fa=int(round((ea-1)*4-14-trim_a));fb=int(round((eb+1)*4-14-trim_a))
   fa=max(0,fa);fb=min(len(Z),fb)
   if fb>fa:mask[fa:fb]=False
  return Z[mask]
 except Exception:
  return np.zeros((0,195),dtype=np.float32)
if __name__=='__main__':
 rows=[json.loads(x) for x in open(TRACE/'index.jsonl')];t=time.time()
 with Pool(10) as p:parts=p.map(one,rows,chunksize=4)
 X=np.concatenate([z for z in parts if len(z)],axis=0)
 print('oov filler frames',X.shape,'sec',time.time()-t,flush=True)
 if len(X)>220000:X=X[np.linspace(0,len(X)-1,220000).astype(int)].copy()
 for k in [16,32,64]:
  t=time.time();gm=GaussianMixture(n_components=k,covariance_type='diag',reg_covar=1e-4,max_iter=100,tol=1e-3,random_state=19).fit(X)
  out={'format':'tiny-explicit-oov-filler-gmm-v1','components':k,'dims':X.shape[1],'means':gm.means_.astype(np.float32),'variances':gm.covariances_.astype(np.float32),'log_weights':np.log(gm.weights_).astype(np.float32),'train_rows':len(rows),'train_frames':int(X.shape[0]),'license':'CC-BY-4.0 FLEURS train only','provenance':'continuous exact-speaker train split; target lexicon word intervals excluded using offline teacher forced alignment; no isolated target-word frames'}
  fn=f'/tmp/fleurs-oov-filler-gmm{k}.pkl';pickle.dump(out,open(fn,'wb'))
  print('trained oov filler',k,'converged',gm.converged_,'lower',gm.lower_bound_,'sec',time.time()-t,flush=True)
