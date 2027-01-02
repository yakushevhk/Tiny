# Cache tri64-balanced symbolic posterior trajectories for train/validation rows.
# Offline research cache; enables sequence-level DTW/hybrid diagnostics without recomputation.
import sys,pickle,numpy as np,time,os
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
m=pickle.load(open('/tmp/msw100-symbolic-tri64bal-model.pkl','rb'));basecache=pickle.load(open('/tmp/msw100-flux-base-cache.pkl','rb'));xs=m['scaler'];xp=m['input_pca'];poly=m['poly'];mu=m['mean'];sd=m['std'];coef=m['ridge'].coef_;inter=m['ridge'].intercept_
def windows(base,past=10,future=10):
 b=base.astype(np.float32);pad=np.pad(b,((past,future),(0,0)),mode='edge');return np.array([pad[max(0,min(len(b)-1,f))+past-past:max(0,min(len(b)-1,f))+past+future+1].reshape(-1) for f in range(len(b))],dtype=np.float32)
# simpler correct indexing without repeated max in slice
def winall(base,past=10,future=10):
 b=base.astype(np.float32);pad=np.pad(b,((past,future),(0,0)),mode='edge');out=[]
 for f in range(len(b)):
  cc=max(0,min(len(b)-1,f))+past;out.append(pad[cc-past:cc+future+1].reshape(-1))
 return np.array(out,dtype=np.float32)
t0=time.time();out={}
for rid,z in basecache.items():
 W=winall(z['base']);S=(poly.transform(xp.transform(xs.transform(W)))@coef.T+inter-mu)/sd
 out[rid]={'label':z['label'],'split':z['split'],'Z':S.astype(np.float16)}
 if len(out)%2000==0:print('done',len(out),'sec',time.time()-t0,flush=True)
pickle.dump(out,open('/tmp/msw100-symbolic-posterior-cache.pkl','wb'))
print('cache rows',len(out),'sec',time.time()-t0,'bytes',os.path.getsize('/tmp/msw100-symbolic-posterior-cache.pkl'),flush=True)
