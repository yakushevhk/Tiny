# Calibrate explicit ridge-discriminant phone/phase scores as multiclass logits.
# The fitted scalar temperature is an explicit deterministic calibration rule;
# no neural runtime component is introduced.
import sys,os,pickle,numpy as np,collections,time,json
from scipy.optimize import minimize_scalar

def posterior_scores(Z,model):
 X=model['scaler'].transform(Z.astype(np.float32));X=model['input_pca'].transform(X);Q=model['poly'].transform(X).astype(np.float64);Q=np.concatenate([Q,np.ones((len(Q),1))],axis=1)
 return (((Q@model['coef'])-model['mean'])/model['std']).astype(np.float32)

def load_labels(src,phase=True):
 cf=pickle.load(open(src,'rb'))['classframes'];pool=collections.defaultdict(list)
 for k,X in cf.items():
  base=k.rsplit('#p',1)[0];parts=base.split('|')
  if len(parts)!=3:continue
  key=parts[1].casefold()
  if phase:key=key+'#p'+k.rsplit('#p',1)[1]
  pool[key].append(X)
 if os.environ.get('FILLER',''):
  fillerobj=pickle.load(open(os.environ.get('FILLER'),'rb'))
  fillerX=(fillerobj['low'] if isinstance(fillerobj,dict) and 'low' in fillerobj else fillerobj).astype(np.float32)
  if fillerX.shape[1]==195:
   keep=[]
   for b in range(4,9):keep.extend(range(b*15,(b+1)*15))
   fillerX=fillerX[:,keep]
  pool['<filler>']=[fillerX]
  if isinstance(fillerobj,dict) and 'high' in fillerobj and os.environ.get('FILLERHIGH','1')!='0':pool['<filler_high>']=[fillerobj['high'].astype(np.float32)]
 return pool

def main():
 modelpath=sys.argv[1] if len(sys.argv)>1 else '/tmp/cont-phonephase-posterior-pca32-cw0.pkl'
 src=sys.argv[2] if len(sys.argv)>2 else '/tmp/fleurs-cw22-frames-ctx2-off14-sref.pkl'
 out=sys.argv[3] if len(sys.argv)>3 else modelpath.replace('.pkl','-logtemp.pkl')
 t=time.time();model=pickle.load(open(modelpath,'rb'));pool=load_labels(src,os.environ.get('PHASE','1')!='0');names=list(model['names']);ni={n:i for i,n in enumerate(names)}
 xs=[];ys=[]
 per=int(os.environ.get('PERCLASS','350'))
 for n in names:
  if n not in pool:continue
  X=np.concatenate(pool[n],axis=0).astype(np.float32)
  if len(X)>per:X=X[np.linspace(0,len(X)-1,per).astype(int)]
  xs.append(X);ys.append(np.full(len(X),ni[n],dtype=np.int32))
 X=np.concatenate(xs,axis=0);y=np.concatenate(ys)
 P=[]
 for st in range(0,len(X),20000):P.append(posterior_scores(X[st:st+20000],model).astype(np.float32))
 P=np.concatenate(P,axis=0)
 rowmax=P.max(axis=1,keepdims=True)
 def nll(alpha):
  # logits are alpha times the standardized discriminant scores.
  Z=P*alpha;Z=Z-Z.max(axis=1,keepdims=True);lse=np.log(np.exp(Z).sum(axis=1));return float((lse-Z[np.arange(len(y)),y]).mean())
 res=minimize_scalar(nll,bounds=(0.02,5.0),method='bounded',options={'xatol':1e-3})
 alpha=float(res.x);Z=P*alpha;Z=Z-Z.max(axis=1,keepdims=True);nll0=float((np.log(np.exp(Z).sum(axis=1))-Z[np.arange(len(y)),y]).mean())
 pred=P.argmax(1);acc=float((pred==y).mean())
 obj=dict(model);obj['logsoftmax_alpha']=alpha;obj['logsoftmax_calibration']={'frames':len(y),'per_class_cap':per,'nll':nll0,'top1':acc,'optimizer':str(res),'source':src}
 pickle.dump(obj,open(out,'wb'))
 print(json.dumps({'out':out,'alpha':alpha,'nll':nll0,'top1':acc,'frames':len(y),'sec':time.time()-t},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
