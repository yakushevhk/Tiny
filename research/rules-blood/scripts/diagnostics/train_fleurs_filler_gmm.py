# Train explicit diagonal Gaussian-mixture filler acoustic models from licensed continuous FLEURS Russian.
# Research-only extraction: final runtime may use only the exported finite means/variances/weights.
import sys,json,pickle,numpy as np,time,os
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
from build_rule_artifacts import readwav
from multiprocessing import Pool
from sklearn.mixture import GaussianMixture
rows=[json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl')]
train=[x for x in rows if x['split']=='train']
def one(x):
 z=B.uv_detail(readwav(x['path']),'uv','cep-energy',trim_rel=0.02,trim_pad=6)[0]
 pad=np.pad(z,((6,6),(0,0)),mode='edge')
 return np.stack([np.concatenate([pad[i+j] for j in range(13)]) for i in range(len(z))],axis=0).astype(np.float32)
def work(x):
 try:return one(x)
 except Exception as e:return np.zeros((0,195),dtype=np.float32)
if __name__=='__main__':
 t=time.time()
 with Pool(12) as p:parts=p.map(work,train,chunksize=4)
 X=np.concatenate([z for z in parts if len(z)],axis=0)
 print('fleurs train frames',X.shape,'sec',time.time()-t,flush=True)
 # Add a deterministic subsample of isolated-word correct-trim frames so the filler covers the exact command acoustic distribution too.
 cache='/tmp/msw100-fixed15-correcttrim-frame-cache.pkl'
 if os.path.exists(cache):
  d=pickle.load(open(cache,'rb'));Xi=np.asarray(d['X'],dtype=np.float32);lens=np.asarray(d['lens'],dtype=np.int64)
  parts=[];pos=0
  # Reconstruct ±6 context only on a deterministic stride; isolated central cache is row-local correct-trim data.
  for ri,n in enumerate(lens):
   z=Xi[pos:pos+n];pos+=int(n)
   if ri%2:continue
   pad=np.pad(z,((6,6),(0,0)),mode='edge')
   ctx=np.stack([np.concatenate([pad[i+j] for j in range(13)]) for i in range(len(z))],axis=0).astype(np.float32)
   parts.append(ctx[::2])
  take=np.concatenate(parts,axis=0)
  if len(take)>150000:take=take[::max(1,len(take)//150000)][:150000]
  X=np.concatenate([X,take],axis=0)
  print('combined frames',X.shape,'isolated sample',take.shape,flush=True)
 # Bounded deterministic训练 subsample; mixture itself is explicit diagonal Gaussian parameters.
 if len(X)>300000:
  ix=np.linspace(0,len(X)-1,300000).astype(int);Xf=X[ix].copy()
 else:Xf=X.copy()
 for k in [16,32,64]:
  t=time.time();gm=GaussianMixture(n_components=k,covariance_type='diag',reg_covar=1e-4,max_iter=100,tol=1e-3,random_state=17,verbose=0).fit(Xf)
  out={'format':'tiny-explicit-filler-gmm-v1','components':k,'dims':X.shape[1],'means':gm.means_.astype(np.float32),'variances':gm.covariances_.astype(np.float32),'log_weights':np.log(gm.weights_).astype(np.float32),'train_rows':len(train),'train_frames':int(X.shape[0]),'fit_frames':int(len(Xf)),'license':'CC-BY-4.0 FLEURS plus CC-BY-4.0 MLCommons MSW isolated train frames','provenance':'continuous exact-speaker train split only; validation/heldout untouched'}
  fn=f'/tmp/fleurs-msw-filler-gmm{k}.pkl';pickle.dump(out,open(fn,'wb'))
  print('trained',k,'converged',gm.converged_,'lower',gm.lower_bound_,'sec',time.time()-t,'file',fn,flush=True)
