import numpy as np

def center_name(n):
 base=str(n).rsplit('#p',1)[0];parts=base.split('|')
 c=parts[1] if len(parts)==3 else base
 return c+'#p'+str(n).rsplit('#p',1)[1]

def center_marginal(P,names):
 keys=[];idx=[]
 for n in names:
  k=center_name(n)
  if k not in keys:keys.append(k)
  idx.append(keys.index(k))
 out=np.full((P.shape[0],len(keys)),-1e9,dtype=np.float32)
 for j,k in enumerate(idx):out[:,k]=np.maximum(out[:,k],P[:,j])
 return out,keys
