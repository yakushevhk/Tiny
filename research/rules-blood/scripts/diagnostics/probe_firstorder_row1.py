# Lightweight exact first-order row1 lattice probe using corrected sparse Wiki LM.
import pickle,numpy as np,os
TAG=os.environ.get('OUTTAG','ascfx');rr=pickle.load(open(f'/tmp/lattice-{TAG}-1.pkl','rb'))
lm=np.load('/tmp/ruwiki-sparse-lm-fixed-top20000-alpha3.npz',allow_pickle=True)
vocab=[str(x) for x in lm['vocab'].tolist()];vi={w:i for i,w in enumerate(vocab)};V=len(vocab);la=np.log(float(lm['alpha']))
EP=lm['edge_prev'];EN=lm['edge_next'];UNI=lm['unigram'];UP=lm['up'];RC=lm['rowconst'];keys=EP.astype(np.int64)*V+EN.astype(np.int64);order=np.argsort(keys,kind='stable');sk=keys[order];sc=lm['edge_cost'][order].astype(np.float32)
def uni(w):return float(UNI[vi[w]]) if w in vi else 20.0
def pc(a,b):
 if a not in vi or b not in vi:return 20.0
 ia,ib=vi[a],vi[b];lo=np.searchsorted(sk,ia*V);hi=np.searchsorted(sk,(ia+1)*V)
 for k in range(lo,hi):
  if int(sk[k]-ia*V)==ib:return float(sc[k])
 return float(RC[ia]-la-np.log(UP[ib]))
def ovlen(p,z):return max(0,min(p['finish'],z['finish'])-max(p['start'],z['start'])+1)
def ofrac(a,b):return ovlen(a,b)/max(1,min(a['finish']-a['start']+1,b['finish']-b['start']+1))
def dedup(rr,dl):
 rr=sorted(rr,key=lambda z:(z['word'],z['start'],z['finish']));out=[]
 for z in rr:
  z=dict(z);z['asc']=z['score']-dl*z['durz'];keep=True
  for k,q in enumerate(out):
   if q['word']==z['word'] and ofrac(q,z)>0.75:
    if z['asc']>q['asc']:out[k]=z
    keep=False;break
  if keep:out.append(z)
 return sorted(out,key=lambda z:(z['start'],z['finish'],-z['asc']))
def decode(dl,beta,ovp,maxov=12):
 cc=dedup([z for z in rr if z['score']>=0],dl);n=len(cc);dp=np.full(n,-1e18);pi=np.full(n,-1,dtype=int);pi2=[]
 for i,z in enumerate(cc):
  dp[i]=z['asc']-beta*uni(z['word'])
  for j in range(i):
   p=cc[j]
   if p['start']>=z['start']:continue
   ov=ovlen(p,z) if p['finish']>=z['start'] else 0
   if ov>maxov:continue
   if ov>0 and ov/max(1,min(p['finish']-p['start']+1,z['finish']-z['start']+1))>0.55:continue
   val=dp[j]+z['asc']-beta*pc(p['word'],z['word'])-ovp*ov
   if val>dp[i]:dp[i]=val;pi[i]=j
 bi=int(np.argmax(dp));path=[]
 while bi>=0:path.append(cc[bi]);bi=int(pi[bi])
 return list(reversed(path)),cc,dp,pi
for dl in [0,2]:
 for ovp in [0,0.5,1]:
  path,cc,dp,pi=decode(dl,1,ovp)
  print('PATH',dl,ovp,[(z['word'],z['start'],z['finish'],round(z['asc'],1),round(float(dp[cc.index(z)]),1)) for z in path if 130<z['start']<430])
  for w,st in [('в',222),('этом',234),('этому',223),('заболевания',147)]:
   arr=[(i,z) for i,z in enumerate(cc) if z['word']==w and abs(z['start']-st)<=2]
   for i,z in arr:
    print(' node',w,z['start'],z['finish'],'asc',z['asc'],'dp',dp[i],'pi',cc[int(pi[i])]['word'] if pi[i]>=0 else None,cc[int(pi[i])]['start'] if pi[i]>=0 else None)
