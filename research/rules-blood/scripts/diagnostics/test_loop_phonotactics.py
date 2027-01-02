import sys,pickle,numpy as np
sys.path.insert(0,'/tmp')
import row_duration_scan_lib,debug_canonical_forced2 as d,probe_boundback_scan as pb
from test_posterior_scan_row0 import posterior_scores
from scanword_duration_explicit_lib import robust_duration_cost_matrix

def pairset():
 ents=dict(pb.g.get('allentries',{}));ents.update(pb.g.get('entries',{}))
 ps=set()
 for pp in ents.values():
  pp=[str(x).casefold() for x in pp]
  for a,b in zip(pp,pp[1:]):ps.add((a,b))
 return ps
PAIRS=pairset()

def loopcost(P,names,per=3,pdurscale=1.0,coef=0.5,phonot=False):
 by={}
 for i,n in enumerate(names):
  if '#p' in n:
   c,q=n.rsplit('#p',1)
   try:q=int(q)
   except Exception:continue
  else:c=n;q=0
  by.setdefault(c,[]).append((q,i))
 phones=sorted(by);R=len(phones)*per;T=P.shape[0];NP=len(phones)
 rem=np.zeros(R,dtype=np.int64);phid=np.zeros(R,dtype=np.int64)
 for ip,p in enumerate(phones):
  av=sorted(by[p]);maxq=max(q for q,i in av)
  for q in range(per):
   want=int(round((q/max(1,per-1))*maxq)) if per>1 else 0
   qq,oi=min(av,key=lambda z:abs(z[0]-want));z=ip*per+q;rem[z]=oi;phid[z]=ip
 emi=(-P[:,rem]).astype(np.float32).T.copy();maxr=48;pc=np.zeros((NP,maxr+1),dtype=np.float32)
 for ip,ph in enumerate(phones):pc[ip]=robust_duration_cost_matrix([ph],pb.g['durstats'],maxr,coef)[0]
 pidx={p:i for i,p in enumerate(phones)}
 allowed=np.zeros((NP,NP),dtype=bool)
 for a in phones:
  for b in phones:
   allowed[pidx[a],pidx[b]]=(a,b) in PAIRS or a==b
 INF=1e20;cost=np.full(R,INF,dtype=np.float32);occ=np.zeros(R,dtype=np.int16)
 for ip in range(NP):cost[ip*per]=emi[ip*per,0];occ[ip*per]=1
 for t in range(1,T):
  new=np.full(R,INF,dtype=np.float32);no=np.zeros(R,dtype=np.int16)
  for z in range(R):
   ec=emi[z,t]
   if cost[z]<INF/2 and cost[z]+ec<new[z]:new[z]=cost[z]+ec;no[z]=occ[z]+1
   if z%per and cost[z-1]<INF/2 and cost[z-1]+ec<new[z]:new[z]=cost[z-1]+ec;no[z]=occ[z-1]+1
  close=np.full(NP,INF,dtype=np.float32)
  for ip in range(NP):
   z=ip*per+per-1
   if cost[z]<INF/2:
    rr=min(int(occ[z]),maxr);close[ip]=cost[z]+pc[ip,rr]*pdurscale
  for jp in range(NP):
   z=jp*per
   if phonot:
    av=np.where(allowed[:,jp])[0];closev=np.min(close[av]) if len(av) else INF
   else:closev=np.min(close)
   v=closev+emi[z,t]
   if v<new[z]:new[z]=v;no[z]=1
  cost=new;occ=no
 return float(np.min(cost))

def resid(row,pm,P,w,a,b,ph):
 raw,fill,margin,counts,phones=d.align_word(row,pm,w,3,a,b,prior=0)
 lc=loopcost(P[a:b+1],list(pm['names']),phonot=ph)
 return raw-lc
pm=pickle.load(open('/tmp/cont-phonephase-posterior-pca32-cw0.pkl','rb'))
print('pairs',len(PAIRS))
cases=[(7,'это',543,563,['это','эта','сша','тесты','что','мне']),(7,'заявление',596,646,['заявление','президент','мне','тесты','гелий']),(0,'назад',96,131,['назад','глаза','тысячи']),(0,'сказал',285,313,['сказок','сказал','сказано']),(0,'что',321,337,['что','уже']),(0,'солнца',574,592,['ан','солнца','сказал'])]
for sel,cw,a,b,words in cases:
 row=row_duration_scan_lib.build_row(sel,['что']);P=posterior_scores(row['Z'],pm)
 print('case',sel,cw,a,b)
 for ph in [False,True]:
  vals=[]
  for w in words:
   try:vals.append((w,round(float(resid(row,pm,P,w,a,b,ph)),1)))
   except Exception as e:vals.append((w,'ERR'))
  print(' phonot',ph,sorted(vals,key=lambda x:x[1] if isinstance(x[1],float) else 999))
