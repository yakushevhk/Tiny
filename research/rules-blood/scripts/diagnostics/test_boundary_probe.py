# Diagnostic: can explicit DSP context features detect word boundaries in running speech?
# Offline teacher forced alignment supplies labels; no runtime teacher dependency is implied.
import sys,json,re,time
from pathlib import Path
import numpy as np
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
from build_rule_artifacts import readwav
from build_fleurs_phone_rules import piece_groups
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

def ctx6(base):
 pad=np.pad(base,((6,6),(0,0)),mode='edge')
 return np.stack([np.concatenate([pad[i+j] for j in range(13)]) for i in range(len(base))],axis=0).astype(np.float32)
def boundary_labels(row):
 x=json.load(open(row['prefix']+'.final.json'));ev=[z for z in x.get('forced_events',[]) if not z.get('blank')];pieces=[z.get('piece','') for z in ev];groups=piece_groups(pieces);words=row['normalized_text'].split()
 pcm=readwav(row['path']);base,ta,tb=B.uv_detail(pcm,'uv','cep-energy',trim_rel=0.02,trim_pad=6);Z=ctx6(base);T=len(Z)
 segs=[];prev=0
 for e in ev:segs.append((prev,int(e['frame'])+1));prev=int(e['frame'])+1
 y=np.zeros(T,dtype=np.int8)
 # Positive labels around every internal word start/end. Sentence edges are excluded.
 for wi,(ga,gb) in enumerate(groups):
  if wi>=len(words):continue
  ea=segs[ga][0];eb=segs[gb-1][1]
  fa=int(round(ea*4-14-ta));fb=int(round(eb*4-14-ta))
  for pos in ([fa] if wi>0 else [])+([fb] if wi+1<len(groups) else []):
   for q in range(pos-1,pos+2):
    if 0<=q<T:y[q]=1
 return Z,y

def main():
 rows=[json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces-upstream/beam1/fulltrain/index.jsonl')][:250]
 Xs=[];ys=[];t=time.time()
 for r in rows:
  try:
   Z,y=boundary_labels(r)
   if len(Z)>20:Xs.append(Z);ys.append(y)
  except Exception:pass
 X=np.concatenate(Xs,axis=0);y=np.concatenate(ys,axis=0)
 # Balanced diagnostic subsample; stride keeps adjacent-frame leakage down.
 pos=np.where(y==1)[0][::2];neg=np.where(y==0)[0][::8]
 if len(neg)>len(pos)*2:neg=neg[np.linspace(0,len(neg)-1,len(pos)*2).astype(int)]
 ix=np.concatenate([pos,neg]);X=X[ix];y=y[ix]
 tr,te=train_test_split(np.arange(len(y)),test_size=.3,random_state=4,stratify=y)
 clf=LogisticRegression(max_iter=500,C=.1).fit(X[tr],y[tr]);p=clf.decision_function(X[te])
 print('frames',X.shape,'pos frac',y.mean(),'sec',time.time()-t,'logistic boundary auc',roc_auc_score(y[te],p))
 # Simple energy-only reference.
 e=X[:,6*15+13];print('energy-only auc',roc_auc_score(y[te],e[te]),'abs-energy auc',roc_auc_score(y[te],-np.abs(e[te])))
 np.save('/tmp/boundary-probe-coef.npy',clf.coef_[0].astype(np.float32));print('coef abs q',np.quantile(np.abs(clf.coef_[0]),[.5,.9,1]))
if __name__=='__main__':main()
