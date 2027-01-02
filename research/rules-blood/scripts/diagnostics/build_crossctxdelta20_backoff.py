# Interpolate sparse cross-context exact mixtures with context-marginalized phone/phase backoff.
# This is explicit hierarchical backoff, not a neural runtime dependency.
import pickle,numpy as np,json
model=pickle.load(open('/tmp/triphone-gaussian-crossctxdelta20freq24-16-adapttrain.pkl','rb'));pmf=pickle.load(open('/tmp/fleurs-phone-backoff-crossctx22-mix16.pkl','rb'))
pn={k:i for i,k in enumerate(pmf['names'])};names=model['names'];K,M,D=model['mu'].shape
mu=np.zeros((K,32,D),np.float32);var=np.ones((K,32,D),np.float32);w=np.full((K,32),-30.0,dtype=np.float32)
missing=[]
mu[:,:16]=model['mu'];var[:,:16]=model['var'];w[:,:16]=model['weights']-np.log(2.0)
for i,k in enumerate(names):
 base,qs=k.rsplit('#p',1);parts=base.split('|');q=int(qs)
 if len(parts)!=3:continue
 candidates=[parts[1]+'#p'+str(q)]
 # phase indices do not always align exactly after adaptive compression; use nearest available phase.
 if candidates[0] not in pn:
  av=[int(x.rsplit('#p',1)[1]) for x in pn if x.startswith(parts[1]+'#p')]
  if av:candidates=[parts[1]+'#p'+str(min(av,key=lambda z:abs(z-q)))]
 j=pn.get(candidates[0])
 if j is None:missing.append(k);continue
 mu[i,16:]=pmf['mu'][j];var[i,16:]=pmf['var'][j];w[i,16:]=pmf['weights'][j]-np.log(2.0)
out=dict(model);out.update({'mu':mu,'var':var,'weights':w,'format':'tiny-crossctx22freq24-triphone-gaussian-backoff32-v1','provenance':'cross-context exact mixtures interpolated with center-phone phase backoff; offline research only','backoff_missing':missing})
path='/tmp/triphone-gaussian-crossctxdelta20freq24-backoff32.pkl';pickle.dump(out,open(path,'wb'))
print(json.dumps({'out':path,'classes':K,'missing_backoff':len(missing)}))
