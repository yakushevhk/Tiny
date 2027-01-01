import sys,pickle,numpy as np
sys.path.insert(0,'/tmp')
from eval_isolated_template import dtw_cost
obj=pickle.load(open('/tmp/minpair-cache.pkl','rb'))
PAIRS=[('был','было'),('который','которые'),('эта','это'),('наша','нашей'),('была','было'),('быть','будет')]
for featname in ('cep','mel'):
 d={k:[(i,f.astype(np.float32)) for i,f in v] for k,v in obj[featname].items()}
 for band in (2.0,4.0,8.0):
  tott=0;totc=0;per=[]
  for a,b in PAIRS:
   trs=[];tes=[]
   for lbl,sp,want in ((a,'train',True),(b,'train',True),(a,'validation',False),(b,'validation',False)):
    for rid,F in d.get((sp,lbl),[]):
     (trs if want else tes).append((lbl,F))
   correct=0;total=0
   for true,F in tes:
    best=None;bl=None
    for lbl,T in trs:
     v=dtw_cost(T,F,band)
     if best is None or v<best:best=v;bl=lbl
    total+=1;correct+=int(bl==true)
   tott+=total;totc+=correct;per.append((a,b,round(correct/max(1,total),2)))
  print(featname,'band',band,'total',round(totc/max(1,tott),3),per)
