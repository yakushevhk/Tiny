# Scalar log-softmax calibration for exact-context ridge discriminants.
import sys,os,pickle,numpy as np,collections,time,json
from scipy.optimize import minimize_scalar

def posterior_scores(Z,model):
 X=model['scaler'].transform(Z.astype(np.float32));X=model['input_pca'].transform(X);Q=model['poly'].transform(X).astype(np.float64);Q=np.concatenate([Q,np.ones((len(Q),1))],axis=1)
 return (((Q@model['coef'])-model['mean'])/model['std']).astype(np.float32)

def load_exactback(src,mincnt):
 cf=pickle.load(open(src,'rb'))['classframes'];pool=collections.defaultdict(list)
 for k,X in cf.items():
  base=k.rsplit('#p',1)[0];parts=base.split('|')
  if len(parts)!=3:continue
  key=k if len(X)>=mincnt else parts[1].casefold()+'#p'+k.rsplit('#p',1)[1]
  pool[key].append(X)
 return pool

def main():
 modelpath=sys.argv[1];src=sys.argv[2];out=sys.argv[3]
 t=time.time();model=pickle.load(open(modelpath,'rb'));pool=load_exactback(src,int(model.get('mincnt',50)));names=list(model['names']);ni={n:i for i,n in enumerate(names)}
 per=int(os.environ.get('PERCLASS','5'));xs=[];ys=[]
 for n in names:
  if n not in pool:continue
  X=np.concatenate(pool[n],axis=0).astype(np.float32)
  if len(X)>per:X=X[np.linspace(0,len(X)-1,per).astype(int)]
  xs.append(X);ys.append(np.full(len(X),ni[n],dtype=np.int32))
 X=np.concatenate(xs,axis=0);y=np.concatenate(ys)
 chunks=[]
 for st in range(0,len(X),5000):chunks.append(posterior_scores(X[st:st+5000],model).astype(np.float32))
 P=np.concatenate(chunks,axis=0)
 def vals(alpha):
  nll=0.0
  for st in range(0,len(y),5000):
   Z=(P[st:st+5000].astype(np.float64)*alpha);Z-=Z.max(axis=1,keepdims=True);lse=np.log(np.exp(Z).sum(axis=1));nll+=float((lse-Z[np.arange(0,min(5000,len(y)-st)),y[st:st+5000]]).sum())
  return nll/len(y)
 res=minimize_scalar(vals,bounds=(0.02,5.0),method='bounded',options={'xatol':1e-3})
 alpha=float(res.x);pred=P.argmax(1);acc=float((pred==y).mean())
 def center(n):
  base=str(n).rsplit('#p',1)[0];parts=base.split('|');return parts[1] if len(parts)==3 else base
 centeracc=float(np.mean([center(names[p])==center(names[t]) for p,t in zip(pred,y)]))
 obj=dict(model);obj['logsoftmax_alpha']=alpha;obj['logsoftmax_calibration']={'frames':len(y),'per_class_cap':per,'nll':vals(alpha),'top1':acc,'center_top1':centeracc,'optimizer':str(res),'source':src}
 pickle.dump(obj,open(out,'wb'))
 print(json.dumps({'out':out,'alpha':alpha,'nll':vals(alpha),'top1':acc,'center_top1':centeracc,'frames':len(y),'sec':time.time()-t},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
