import sys,pickle,numpy as np
sys.path.insert(0,'/tmp')
import row_duration_scan_lib,debug_canonical_forced2 as d
import test_canonical_posterior_trie as tcp
from test_posterior_scan_row0 import posterior_scores as raw_posterior_scores
from loop_phonot_lib import loopcost

def merged_scores(Z,model):
 P=raw_posterior_scores(Z,model);names=list(model['names'])
 keys=[];idx=[]
 for n in names:
  k=n.replace('ː','')
  if k not in keys:keys.append(k)
  idx.append(keys.index(k))
 out=np.full((P.shape[0],len(keys)),-1e9,dtype=np.float32)
 for j,k in enumerate(idx):out[:,k]=np.maximum(out[:,k],P[:,j])
 return out
class MergedModel:
 def __init__(self,model):
  self.model=model;self.names=sorted(set(n.replace('ː','') for n in model['names']))
  # sorted order differs from construction keys; wrapped function must use its own stable keys.
def make_wrapper(model):
 keys=[];idx=[]
 for n in model['names']:
  k=n.replace('ː','')
  if k not in keys:keys.append(k)
  idx.append(keys.index(k))
 def f(Z,m):
  P=raw_posterior_scores(Z,model)
  out=np.full((P.shape[0],len(keys)),-1e9,dtype=np.float32)
  for j,k in enumerate(idx):out[:,k]=np.maximum(out[:,k],P[:,j])
  return out
 return f,keys
pm=pickle.load(open('/tmp/cont-phonephase-posterior-pca32-cw0.pkl','rb'))
wrap,mergednames=make_wrapper(pm)
orig=tcp.posterior_scores
# evaluate baseline then merged; restore around each because d.align_word references tcp global indirectly
def evalset(merge):
 if merge:tcp.posterior_scores=lambda Z,m:wrap(Z,m)
 else:tcp.posterior_scores=orig
 # monkeypatch names model proxy only needed where names queried; align passes pm to posterior inputs which uses model names. create shallow proxy
 class Proxy(dict):
  pass
 px=dict(pm);px['names']=mergednames if merge else pm['names']
 cases=[(7,'это',543,563,['это','эта','сша','тесты','что','мне']),(7,'заявление',596,646,['заявление','президент','мне','тесты','гелий']),(0,'назад',96,131,['назад','глаза','тысячи']),(0,'сказал',285,313,['сказок','сказал','сказано']),(0,'что',321,337,['что','уже']),(0,'солнца',574,592,['ан','солнца','сказал'])]
 allout=[]
 for sel,cw,a,b,words in cases:
  row=row_duration_scan_lib.build_row(sel,['что'])
  P=(wrap(row['Z'],pm) if merge else orig(row['Z'],pm));names=mergednames if merge else list(pm['names'])
  vals=[]
  for w in words:
   try:
    raw,fill,margin,counts,phones=d.align_word(row,px,w,3,a,b,prior=0)
    lc=loopcost(P[a:b+1],names,phonot=True)
    vals.append((w,round(float(raw-lc),1)))
   except Exception as e:vals.append((w,'ERR'+str(e)[:20]))
  allout.append((sel,cw,sorted(vals,key=lambda x:x[1] if isinstance(x[1],float) else 999)))
 tcp.posterior_scores=orig
 return allout
for merge in [False,True]:
 print('MERGE',merge)
 for x in evalset(merge):print(x)
