import numpy as np
from sklearn.tree import DecisionTreeClassifier
z=np.load('/tmp/msw100-alltrain-rerank-validation.npz',allow_pickle=True);Str,Sva,ytr,yva=z['Str'],z['Sva'],z['ytr'],z['yva']
def zrow(S):return (S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9)
def augment(S):
 Z=zrow(S);o=np.sort(S,1);oz=np.sort(Z,1)
 return np.concatenate([S,Z,o[:,:5],oz[:,:5],(o[:,1]-o[:,0])[:,None],(oz[:,1]-oz[:,0])[:,None]],1)
Atr=augment(Str);Ava=augment(Sva)
for leaf in [1,5,20]:
 for depth in [12,15,20,None]:
  clf=DecisionTreeClassifier(max_depth=depth,min_samples_leaf=leaf,random_state=0)
  clf.fit(Atr,ytr);print('tree',depth,'leaf',leaf,'train',np.mean(clf.predict(Atr)==ytr),'validation',np.mean(clf.predict(Ava)==yva),'leaves',clf.get_n_leaves(),flush=True)
