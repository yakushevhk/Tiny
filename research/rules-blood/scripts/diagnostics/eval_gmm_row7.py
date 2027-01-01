import sys,pickle,numpy as np
sys.path.insert(0,'/tmp')
import row_duration_scan_lib
def gmm_scores(Z,gm):
 sc=gm['scaler'];pca=gm['input_pca'];names=gm['names']
 Zp=pca.transform(sc.transform(Z.astype(np.float32))).astype(np.float32)
 K=len(names);out=np.full((len(Zp),K),-30.0,dtype=np.float32)
 for i,c in enumerate(names):
  cl=gm['classes'][c];centers=cl['centers'];vv=cl['vars'];logw=cl['logw']
  D=Zp[:,None,:]-centers[None,:,:]
  ll=-0.5*((D*D)/vv[None,:,:]).sum(2)-0.5*np.log(vv).sum(1)[None,:]+logw[None,:]
  mx=ll.max(1,keepdims=True);out[:,i]=(mx+np.log(np.exp(ll-mx).sum(1,keepdims=True)))[:,0]
 return out
if __name__=='__main__':
 import os
 row=row_duration_scan_lib.build_row(7,['что'])
 gm=pickle.load(open(os.environ.get('GM','/tmp/piece-gmm-pca64.pkl'),'rb'))
 P=gmm_scores(row['Z'],gm);names=list(gm['names']);ix={n:i for i,n in enumerate(names)}
 print('classes',len(names))
 for lab,a,b in [('ша#p1',332,344),('вал#p1',528,534),('▁это#p1',578,586),('▁при#p1',464,472),('вет#p1',496,504)]:
  if lab not in ix:print(lab,'missing');continue
  ranks=[]
  for fr in range(a,b):
   order=np.argsort(-P[fr]);ranks.append(int(np.where(order==ix[lab])[0][0]))
  correct=float(P[a:b,ix[lab]].mean())
  wrong=P[a:b].copy();wrong[:,ix[lab]]=-1e9;bw=float(wrong.max(1).mean())
  print(lab,'medrank',int(np.median(ranks)),'margin',round(correct-bw,2))
 fr=50
 order=np.argsort(-P[fr]);print('silence frame50 top:',[(names[order[j]],round(float(P[fr,order[j]]),1)) for j in range(4)])
 fillerix=ix.get('<filler>')
 if fillerix is not None:print('filler: silence mean',round(float(P[40:60,fillerix].mean()),2),'speech mean',round(float(P[300:400,fillerix].mean()),2))
