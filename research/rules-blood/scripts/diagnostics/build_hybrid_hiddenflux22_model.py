# Combine validated isolated Gaussian mixtures with corrected continuous hidden/spectral-flux mixtures.
import pickle,numpy as np,json,time
base=pickle.load(open('/tmp/msw100-triphone-gaussian-correcttrim-ctx6-mix8.pkl','rb'))
cont=pickle.load(open('/tmp/triphone-gaussian-hiddenflux22-16-adapttrain.pkl','rb'))
cont2=pickle.load(open('/tmp/msw100-triphone-gaussian-expanded16-adapttrain-ctx6.pkl','rb'))
ci={k:i for i,k in enumerate(cont['names'])};ci2={k:i for i,k in enumerate(cont2['names'])};names=base['names'];K,M,D=base['mu'].shape
mu=np.zeros((K,16,D),np.float32);var=np.ones((K,16,D),np.float32);w=np.full((K,16),-30.0,dtype=np.float32)
missing=[];used=0
mu[:,:8]=base['mu'];var[:,:8]=base['var'];w[:,:8]=base['weights']-np.log(2.0)
for i,n in enumerate(names):
 j=ci.get(n)
 src=None
 if j is not None:src=cont
 elif ci2.get(n) is not None:j=ci2[n];src=cont2
 if src is None:missing.append(n);continue
 mu[i,8:]=src['mu'][j][:8];var[i,8:]=src['var'][j][:8];w[i,8:]=src['weights'][j][:8]-np.log(2.0);used+=1
out={'names':names,'mu':mu,'var':var,'weights':w,'nphases':base['nphases'],'provenance':'hybrid isolated8 + corrected hiddenflux22 continuous8/16 mixtures for original closed-lexicon classes; offline research only','continuous_missing':missing,'continuous_used':used}
path='/tmp/msw100-triphone-gaussian-hybrid16-hiddenflux22-ctx6.pkl';pickle.dump(out,open(path,'wb'))
print(json.dumps({'out':path,'used':used,'missing':len(missing),'classes':K}))
