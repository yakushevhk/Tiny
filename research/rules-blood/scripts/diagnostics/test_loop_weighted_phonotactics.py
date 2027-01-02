import sys,pickle,numpy as np
sys.path.insert(0,'/tmp')
import row_duration_scan_lib,debug_canonical_forced2 as d,probe_boundback_scan as pb
from test_posterior_scan_row0 import posterior_scores
from scanword_duration_explicit_lib import robust_duration_cost_matrix

def build_phone_lm():
 lm=np.load('/tmp/ruwiki-sparse-lm-fixed-top20000-alpha3.npz',allow_pickle=True)
 vocab=list(map(str,lm['vocab']));un=lm['unigram'].astype(np.float64)
 weights={w:float(np.exp(-un[i])) for i,w in enumerate(vocab)}
 base=sorted(set(n.split('#p')[0] for n in pickle.load(open('/tmp/cont-phonephase-posterior-pca32-cw0.pkl','rb'))['names']))
 pi={p:i for i,p in enumerate(base)};K=len(base)
 counts=np.ones((K,K),dtype=np.float64)*1e-5
 rowmass=np.ones(K,dtype=np.float64)*1e-5
 for wi,w in enumerate(vocab):
  pp=None
  if w in pb.g.get('entries',{}):pp=pb.g['entries'][w]
  elif w in pb.g.get('allentries',{}):pp=pb.g['allentries'][w]
  if not pp:continue
  pp=[str(x).casefold() for x in pp]
  wt=weights.get(w,1e-8)
  for a,b in zip(pp,pp[1:]):
   if a in pi and b in pi:counts[pi[a],pi[b]]+=wt
 # unobserved small mass already; conditional cost
 cost=-np.log(counts/counts.sum(axis=1,keepdims=True))
 return base,pi,cost,counts
BASE,PI,TRCOST,TRCOUNTS=build_phone_lm()

def word_phono_cost(pp):
 return float(sum(TRCOST[PI[str(a).casefold()],PI[str(b).casefold()]] for a,b in zip(pp,pp[1:]) if str(a).casefold() in PI and str(b).casefold() in PI))

def loopcost2(P,names,per=3,pdurscale=1.0,coef=0.5,trscale=1.0):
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
 tr=np.full((NP,NP),10.0,dtype=np.float32)
 for i,a in enumerate(phones):
  for j,b in enumerate(phones):
   if i!=j and a in PI and b in PI:tr[i,j]=trscale*TRCOST[PI[a],PI[b]]
   elif i==j:tr[i,j]=np.inf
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
  bestclose=(close[:,None]+tr).min(axis=0)
  for jp in range(NP):
   z=jp*per;v=bestclose[jp]+emi[z,t]
   if v<new[z]:new[z]=v;no[z]=1
  cost=new;occ=no
 return float(np.min(cost))

def pron(w):
 if w in pb.g['entries']:return pb.g['entries'][w]
 if w in pb.g.get('allentries',{}):return pb.g['allentries'][w]
 import explicit_russian_g2p as rg2p
 return rg2p.variants(w)[0]
def resid(row,pm,P,w,a,b,trs):
 raw,fill,margin,counts,phones=d.align_word(row,pm,w,3,a,b,prior=0)
 lc=loopcost2(P[a:b+1],list(pm['names']),trscale=trs)
 return raw+trs*word_phono_cost(pron(w))-lc
pm=pickle.load(open('/tmp/cont-phonephase-posterior-pca32-cw0.pkl','rb'))
print('phone lm base',len(BASE),'sample заявление',word_phono_cost(pron('заявление')),'гелий',word_phono_cost(pron('гелий')))
cases=[(7,'это',543,563,['это','эта','сша','тесты','что','мне']),(7,'заявление',596,646,['заявление','президент','мне','тесты','гелий']),(0,'назад',96,131,['назад','глаза','тысячи']),(0,'сказал',285,313,['сказок','сказал','сказано']),(0,'что',321,337,['что','уже']),(0,'солнца',574,592,['ан','солнца','сказал'])]
for trs in [0.5,1.0]:
 print('TRSCALE',trs)
 for sel,cw,a,b,words in cases:
  row=row_duration_scan_lib.build_row(sel,['что']);P=posterior_scores(row['Z'],pm)
  vals=[]
  for w in words:
   try:vals.append((w,round(float(resid(row,pm,P,w,a,b,trs)),1)))
   except Exception as e:vals.append((w,'ERR'+str(e)[:20]))
  print(sel,cw,sorted(vals,key=lambda x:x[1] if isinstance(x[1],float) else 999))
