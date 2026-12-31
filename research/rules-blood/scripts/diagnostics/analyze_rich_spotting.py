# Rich score-shape analysis for keyword/filler backtrace matrices.
import sys,json,re,pickle
import numpy as np
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
# Reuse interval extraction without running analyzer main.
exec(open('/tmp/analyze_spotting_positions.py').read().split('def main(')[0])

def load_entries(fn,modelp):
 z=np.load(fn,allow_pickle=True);Ic=z['Ic'];labs=[str(x) for x in z['labs']]
 rows=[]
 for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl'):
  r=json.loads(x)
  if r['split']=='validation':rows.append(r)
 traces={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
 model=pickle.load(open(modelp,'rb'));pron=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'];nph=model['nphases'];st={}
 for w in labs:
  ph=[p.casefold() for p in pron[w]['phones']];st[w]=sum(nph.get(('<w>' if u==0 else ph[u-1])+'|'+p+'|'+('</w>' if u+1==len(ph) else ph[u+1]),1) for u,p in enumerate(ph))
 es=[]
 for i,r in enumerate(rows):
  inter=intervals_for(r,traces[r['id']])
  for j,w in enumerate(labs):
   a=Ic[i,j].astype(float);raw,cnt,first,last=a[:4]
   if last<first:last=first+max(cnt-1,0)
   ov=0
   for x,y in inter.get(w,[]):ov=max(ov,max(0,min(last,y)-max(first,x)+1)/max(1,min(y-x+1,last-first+1)))
   hit=bool(inter.get(w));loc=hit and ov>=0.25
   edge=a[4];internal=a[5];minimp=a[6];posfrac=a[7]/max(cnt,1);durratio=cnt/st[w]
   # edge/internal per-frame normalization assumes 6 edge states when possible.
   ecnt=min(cnt,6);icnt=max(cnt-ecnt,1)
   feat=np.array([raw,raw/cnt,edge,edge/max(ecnt,1),internal/icnt,edge/max(ecnt,1)-internal/icnt,minimp,posfrac,durratio,first,last,cnt])
   es.append({'row':i,'word':w,'hit':hit,'loc':loc,'a':a,'feat':feat})
 return es,labs,len(rows)

def report(fn,modelp):
 es,labs,nr=load_entries(fn,modelp);y=np.array([e['loc'] for e in es]);X=np.stack([e['feat'] for e in es]);names=['raw','pf','edge','edgepf','internalpf','edge_minus_internal','minimp','posfrac','durratio','first','last','cnt']
 print('entries',len(es),'localized positives',int(y.sum()),'raw-trace mismatch med/max',float(np.median(np.abs(X[:,0]-np.array([e['a'][11] for e in es])))),float(np.max(np.abs(X[:,0]-np.array([e['a'][11] for e in es])))))
 print('univariate localized AUC')
 vals=[]
 for k,n in enumerate(names):
  try:auc=roc_auc_score(y,X[:,k])
  except:auc=float('nan')
  vals.append((abs(auc-0.5),auc,n))
 for _,auc,n in sorted(vals,reverse=True):print(n,round(auc,4))
 # Compact interpretable feature sets; row-grouped cross-validation avoids same-utterance leakage.
 sets={'pf':[1],'pf+edge':[1,3,5],'shape':[1,5,6,7,8],'all':list(range(9))}
 groups=np.array([e['row'] for e in es])
 for sn,cols in sets.items():
  pred=np.zeros(len(y))
  for tr,te in GroupKFold(5).split(X,y,groups):
   clf=LogisticRegression(max_iter=1000,class_weight='balanced',C=0.1).fit(X[tr][:,cols],y[tr]);pred[te]=clf.decision_function(X[te][:,cols])
  print('crossval logistic',sn,'auc',round(roc_auc_score(y,pred),4),'coef-ish cols',cols)
 return es,X,y,names
if __name__=='__main__':report(sys.argv[1],sys.argv[2])
