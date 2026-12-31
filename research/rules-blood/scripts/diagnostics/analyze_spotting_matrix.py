import sys,numpy as np,json,re,pickle
from sklearn.metrics import roc_auc_score
path=sys.argv[1];z=np.load(path,allow_pickle=True);Ic=z['Ic'];labs=[str(x) for x in z['labs']]
rows=[]
for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl'):
 r=json.loads(x)
 if r['split']=='validation':rows.append(r)
pron=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'];base=pickle.load(open('/tmp/msw100-triphone-gaussian-correcttrim-ctx6-mix8.pkl','rb'));nph=base['nphases']
def bk(phones,u):
 p=phones[u];l='<w>' if u==0 else phones[u-1];r='</w>' if u+1==len(phones) else phones[u+1];return l+'|'+p+'|'+r
def slen(lab):
 phones=[p.casefold() for p in pron[lab]['phones']];return sum(nph.get(bk(phones,u),1) for u in range(len(phones)))
lens=np.array([slen(x) for x in labs]);lex=set(labs);mask=np.zeros((len(rows),len(labs)),dtype=bool)
for i,r in enumerate(rows):
 hh=set(re.findall('[а-яё]+',r['ref'].casefold()))&lex
 for j,w in enumerate(labs):mask[i,j]=w in hh
raw=Ic[:,:,0];cnt=np.maximum(Ic[:,:,1],1) if Ic.ndim==3 else lens[None,:]*np.ones((len(rows),1));ratio=cnt/lens
variants={'raw':raw,'perstate':raw/lens,'perframe':raw/cnt}
for lo,hi in [(0.8,5.0),(1.0,4.0)]:variants[f'perframe_dur{lo}-{hi}']=np.where((ratio>=lo)&(ratio<=hi),raw/cnt,-1000.0)
print(path,'positive',mask.sum())
for name,M in variants.items():
 pos=M[mask];neg=M[~mask];score=np.r_[pos,neg];y=np.r_[np.ones(len(pos)),np.zeros(len(neg))];auc=roc_auc_score(y,score)
 negmax=[]
 for i in range(len(rows)):
  zz=M[i].copy();zz[mask[i]]=-1e9;negmax.append(zz.max())
 negmax=np.array(negmax)
 best=None
 for thr in np.linspace(np.percentile(neg,90),max(pos.max(),neg.max()),1000):
  pc=np.mean(pos>thr);rowfa=np.mean(negmax>thr)
  if rowfa<.05 and (best is None or pc>best[0]):best=(pc,thr,rowfa,np.mean(neg>thr))
 print(name,'auc',round(float(auc),4),'posmed/p10/p90',round(float(np.median(pos)),2),round(float(np.quantile(pos,.1)),2),round(float(np.quantile(pos,.9)),2),'negmed/p90/p99/max',round(float(np.median(neg)),2),round(float(np.quantile(neg,.9)),2),round(float(np.quantile(neg,.99)),2),round(float(neg.max()),2),'best-rowfa5',best)
print('ratio pos/neg med',round(float(np.median(ratio[mask])),3),round(float(np.median(ratio[~mask])),3))
