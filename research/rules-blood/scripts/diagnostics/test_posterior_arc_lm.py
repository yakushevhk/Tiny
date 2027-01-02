import pickle,numpy as np,os,collections
from bisect import bisect_right
fn=os.environ.get('ARC','/tmp/triems-0-k2-occ0.1-dpen0-scap24-hd0-smin1-postcont-phone-posterior-pca32-pdur0.25.pkl')
x=pickle.load(open(fn,'rb'));v=x['vocab'];vi={w:i for i,w in enumerate(v)};M=x['marginnow'];S=x['startnow'];T=len(M);WIP=5
lm=dict(np.load(os.environ.get('ARCLM','/tmp/ruwiki-sparse-lm-fixed-top20000-alpha3.npz')))
inmap=collections.defaultdict(list)
for p,n,c in zip(lm['edge_prev'],lm['edge_next'],lm['edge_cost']):inmap[int(n)].append((int(p),float(c)))
edgecost={(int(p),int(n)):float(c) for p,n,c in zip(lm['edge_prev'],lm['edge_next'],lm['edge_cost'])}
la=np.log(float(lm['alpha']));rowc=lm['rowconst'];up=lm['up'];uni=lm['unigram']
wstats=pickle.load(open('/tmp/fleurs-word-durations-continuous.pkl','rb'))['words']
phstats=pickle.load(open('/tmp/fleurs-phone-duration-stats-blanksplit22.pkl','rb'))['phones']
try:
 import probe_boundback_scan as pb
 entries_all=pb.g['entries']
except Exception:entries_all={}
dmu=np.ones(len(v),dtype=np.float32)*40;dsd=np.ones(len(v),dtype=np.float32)*12
for ii,w in enumerate(v):
 xx=wstats.get(w)
 if xx and xx.get('n',0)>=3:
  dmu[ii]=float(xx['mean']);dsd[ii]=max(8.0,float(xx.get('std',0.0)),float(xx['mean'])*0.25)
 else:
  ph=entries_all.get(w,[]);pest=sum(phstats.get(str(p).casefold(),{'mean':8.0})['mean'] for p in ph);mu=max(10.0,10.69659492-2.08842865*len(ph)+0.98702155*pest);dmu[ii]=mu;dsd[ii]=max(12.0,mu*.3)
durscale=float(os.environ.get('DPENARC','0'))
def extract(K=500,oracle=True,refrow=0):
 arcs=[]
 for t in range(T):
  st=S[t];mm=M[t];ok=(st>=0)&(mm>-1e20);ids=np.where(ok)[0]
  if not len(ids):continue
  sc=mm[ids]+WIP
  if durscale:
   ln=(t-st[ids]+1).astype(np.float32);zz=(ln-dmu[ids])/np.maximum(dsd[ids],1.0);sc=sc-durscale*zz*zz
  kk=min(K,len(ids));part=np.argpartition(-sc,kk-1)[:kk]
  for z in part:arcs.append((float(sc[z]),int(ids[z]),int(st[ids[z]]),t))
 if oracle:
  refs=pickle.load(open('/tmp/fleurs-cont-validation-fullrefs.pkl','rb'))['rows'][refrow]
  for w,a,b in refs:
   if w not in vi:continue
   wi=vi[w];zz=[]
   # broad acoustic diagnostic window, because teacher token ends are padded
   for t in range(max(0,a-5),min(T,b+10)):
    st=int(S[t,wi]);mm=float(M[t,wi])
    if st>=0 and mm>-1e20:
     sc0=mm+WIP
     if durscale:
      ln=float(t-st+1);zq=(ln-float(dmu[wi]))/max(float(dsd[wi]),1.0);sc0-=durscale*zq*zq
     zz.append((sc0,wi,int(st),t))
   if zz:arcs.append(max(zz))
 out=[];by={}
 for z in arcs:by.setdefault(z[1],[]).append(z)
 for wi,zz in by.items():
  sel=[]
  for z in sorted(zz,reverse=True):
   sc,wi2,s,e=z
   if all(min(e,e2)-max(s,s2)<=0 or (min(e,e2)-max(s,s2))/max(1,min(e-s+1,e2-s2+1))<0.3 for _,_,s2,e2 in sel):sel.append(z)
  out.extend(sel[:30])
 return sorted(out,key=lambda z:(z[3],z[2]))
def decode_lm(arcs,wip=5,lmscale=0.2,gap=int(os.environ.get("GAP","16"))):
 n=len(arcs);dp=np.full(n,-1e20);bp=np.full(n,-1,np.int32)
 # Corrected transition control: sparse LM edges must not determine which words
 # are allowed to be adjacent. Acoustic/filler continuity is computed for every
 # predecessor arc in the bounded gap; the LM only changes the cost of that
 # transition. The older implementation iterated only explicit incoming edges,
 # so missing bigram data made correct chains formally impossible even at low
 # lmscale.
 bestend=[(-1e20,-1,-1) for _ in range(T+2)]
 for ai,(sc,wi,s,e) in enumerate(arcs):
  best=sc-wip-lmscale*float(uni[wi]);bj=-1
  base0=-1e20;aid0=-1;pw0=-1
  lo=max(0,s-gap-1);ovmax=int(os.environ.get('OVMAX','0'));ovpen=float(os.environ.get('OVPEN','0'))
  hi=min(e,s+ovmax)
  for ee in range(lo,hi):
   base,aid,pw=bestend[ee]
   if aid>=0:
    overlap=max(0,ee-s+1);candbase=base-ovpen*overlap
    if candbase>base0:base0=candbase;aid0=aid;pw0=pw
  if aid0>=0:
   tr=edgecost.get((pw0,wi),float(rowc[pw0]-la-np.log(up[wi])))
   val=base0-lmscale*tr+sc-wip
   if val>best:best=val;bj=aid0
  dp[ai]=best;bp[ai]=bj
  if best>bestend[e][0]:bestend[e]=(float(best),ai,wi)
 bi=int(np.argmax(dp));out=[]
 while bi>=0:
  sc,wi,s,e=arcs[bi];out.append((wi,s,e,float(dp[bi])));bi=int(bp[bi])
 return float(dp.max()),out[::-1]
refrow=int(os.environ.get('REFROW',str(int(x.get('sp',0)))))
arcs=extract(int(os.environ.get('ENDK','500')),os.environ.get('ORACLE','1')!='0',refrow)
print('narcs',len(arcs))
for lms in [0.05,0.1,0.2,0.5,1.0]:
 for wip in [2,5,10]:
  sc,ev=decode_lm(arcs,wip,lms)
  import json
  targs=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
  te=[(v[w],s,e) for w,s,e,z in ev if v[w] in targs]
  print('lms',lms,'wip',wip,'score',round(sc,1),'targetevents',te,'events',[(v[w],s,e) for w,s,e,z in ev])
print('correct arcs')
refs=pickle.load(open('/tmp/fleurs-cont-validation-fullrefs.pkl','rb'))['rows'][refrow]
for w,a,b in refs:
 if w in vi:print(w,sorted([z for z in arcs if z[1]==vi[w]],reverse=True)[:2])
