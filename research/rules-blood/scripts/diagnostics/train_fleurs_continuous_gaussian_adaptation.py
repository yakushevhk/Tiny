# Train explicit continuous-speech Gaussian components from noisy teacher-guided FLEURS alignments
# and build a transparent isolated+continuous mixture adaptation. Research-only offline step.
import pickle,numpy as np,time,json
from pathlib import Path
from sklearn.cluster import KMeans
base=pickle.load(open('/tmp/msw100-triphone-gaussian-correcttrim-ctx6-mix8.pkl','rb'))
cf=pickle.load(open('/tmp/fleurs-continuous-triphone-frames-ctx6.pkl','rb'))['classframes']
names=base['names'];iso_mu=base['mu'];iso_var=base['var'];iso_w=base['weights'];K,mix,D=iso_mu.shape
assert mix==8
cont_mu=iso_mu.copy();cont_var=iso_var.copy();cont_w=iso_w.copy();trained=[];fallback=[]
t=time.time()
for ki,name in enumerate(names):
 X=cf.get(name)
 if X is not None and len(X)>=24:
  X=np.asarray(X,dtype=np.float32)
  km=KMeans(n_clusters=8,n_init=1,random_state=17).fit(X)
  for q in range(8):
   z=X[km.labels_==q]
   if len(z)<2:z=X
   cont_mu[ki,q]=z.mean(0);cont_var[ki,q]=z.var(0)+0.03;cont_w[ki,q]=np.log(len(z)/len(X)+1e-6)
  trained.append((name,len(X)))
 else:
  fallback.append((name,0 if X is None else len(X)))
print('continuous components trained',len(trained),'fallback',len(fallback),'sec',time.time()-t,flush=True)
# Continuous-only fallback model: isolated parameters where continuous evidence is absent.
cont_model={'names':names,'mu':cont_mu,'var':cont_var,'weights':cont_w,'nphases':base['nphases'],'continuous_trained':trained,'fallback':fallback,'provenance':'FLEURS train forced-alignment uniform phone/phase extraction; isolated Gaussian fallback; offline research only'}
pickle.dump(cont_model,open('/tmp/msw100-triphone-gaussian-continuous-fallback-ctx6-mix8.pkl','wb'))
# Proper 16-component class-conditional mixture with equal isolated/continuous domain prior.
hy_mu=np.concatenate([iso_mu,cont_mu],axis=1).astype(np.float32)
hy_var=np.concatenate([iso_var,cont_var],axis=1).astype(np.float32)
hy_w=np.concatenate([iso_w-np.log(2.0),cont_w-np.log(2.0)],axis=1).astype(np.float32)
hy_model={'names':names,'mu':hy_mu,'var':hy_var,'weights':hy_w,'nphases':base['nphases'],'continuous_trained':trained,'fallback':fallback,'provenance':'8 isolated MSW Gaussian components plus 8 FLEURS continuous forced-alignment components per class when enough frames; duplicated isolated fallback otherwise'}
pickle.dump(hy_model,open('/tmp/msw100-triphone-gaussian-hybrid16-ctx6.pkl','wb'))
print(json.dumps({'continuous':'/tmp/msw100-triphone-gaussian-continuous-fallback-ctx6-mix8.pkl','hybrid':'/tmp/msw100-triphone-gaussian-hybrid16-ctx6.pkl','classes':K,'trained_classes':len(trained),'frames':sum(x[1] for x in trained),'sec':time.time()-t}),flush=True)
