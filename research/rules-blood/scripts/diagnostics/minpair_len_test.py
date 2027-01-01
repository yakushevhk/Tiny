import sys,pickle,numpy as np
sys.path.insert(0,'/tmp')
from eval_isolated_template import dtw_cost
obj=pickle.load(open('/tmp/minpair-cache.pkl','rb'))
PAIRS=[('был','было'),('который','которые'),('эта','это'),('наша','нашей'),('была','было'),('быть','будет')]
d={k:[(i,f.astype(np.float32)) for i,f in v] for k,v in obj['cep'].items()}
# length-only separation per pair
print('== length-only distributions (validation)')
for a,b in PAIRS:
 la=[len(f) for i,f in d.get(('validation',a),[])];lb=[len(f) for i,f in d.get(('validation',b),[])]
 print(a, sorted(la), b, sorted(lb))
# combined: dtw + alpha*|lenT-lenF|/lenT penalty scan
for alpha in (0.0,2.0,5.0,10.0):
 tott=0;totc=0;per=[]
 for a,b in PAIRS:
  trs=[];tes=[]
  for lbl,sp,want in ((a,'train',1),(b,'train',1),(a,'validation',0),(b,'validation',0)):
   for rid,F in d.get((sp,lbl),[]):
    (trs if want else tes).append((lbl,F))
  correct=0;total=0
  for true,F in tes:
   best=None;bl=None
   for lbl,T in trs:
    v=dtw_cost(T,F,8.0)+alpha*abs(len(T)-len(F))/max(1,len(T))
    if best is None or v<best:best=v;bl=lbl
   total+=1;correct+=int(bl==true)
  tott+=total;totc+=correct;per.append(round(correct/max(1,total),2))
 print('alpha',alpha,'total',round(totc/max(1,tott),3),per)
