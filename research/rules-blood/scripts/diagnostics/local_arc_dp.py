import pickle,numpy as np,sys,os
fn=sys.argv[1] if len(sys.argv)>1 else '/tmp/triecur-0-wip5-lms0-dpen0-hd1-ct1-occ0.1-adv0.pkl'
x=pickle.load(open(fn,'rb'));v=x['vocab'];vi={w:i for i,w in enumerate(v)};L=x['localnow'];S=x['startnow'];fc=x['fc'];pref=np.r_[0,np.cumsum(fc)];T=len(fc)
K=int(os.environ.get('ENDK','200'));WIP=float(os.environ.get('DPWIP','5'))
def extract(K=200,oracle=False):
 arcs=[]
 for t in range(T):
  st=S[t];lc=L[t];ok=(st>=0)&(lc<1e20)
  ids=np.where(ok)[0]
  if not len(ids):continue
  sc=pref[t+1]-pref[st[ids]]-lc[ids]
  kk=min(K,len(ids));part=np.argpartition(-sc,kk-1)[:kk]
  for z in part:
   arcs.append((float(sc[z]),int(ids[z]),int(st[ids[z]]),t))
 if oracle:
  refs=pickle.load(open('/tmp/fleurs-cont-validation-fullrefs.pkl','rb'))['rows'][int(x.get('sp',0))]
  for w,a,b in refs:
   if w not in vi:continue
   wi=vi[w];best=None
   for t in range(max(0,b-16),min(T,b+17)):
    st=int(S[t,wi]);lc=float(L[t,wi])
    if st<0 or lc>1e20:continue
    sc=float(pref[t+1]-pref[st]-lc)
    if best is None or sc>best[0]:best=(sc,wi,st,t)
   if best:arcs.append(best)
 # per-word nonmax suppression, score-priority, overlap ratio > .3 suppress
 out=[]
 by={}
 for z in arcs:by.setdefault(z[1],[]).append(z)
 for wi,zz in by.items():
  sel=[]
  for z in sorted(zz,reverse=True):
   sc,wi2,s,e=z
   if all(min(e,e2)-max(s,s2)<=0 or (min(e,e2)-max(s,s2))/max(1,min(e-s+1,e2-s2+1))<0.3 for _,_,s2,e2 in sel):
    sel.append(z)
  out.extend(sel[:40])
 return sorted(out,key=lambda z:z[3])
def decode(arcs,wip=5):
 # free gaps: filler baseline covers all nonword frames, so only nonoverlap matters
 dp=np.zeros(T+1);bp=np.full(T+1,-1,np.int32);bw=np.full(T+1,-1,np.int32)
 byend={}
 for z in arcs:byend.setdefault(z[3],[]).append(z)
 for t in range(T):
  # default filler extension carries previous best
  if dp[t]>dp[t+1]:dp[t+1]=dp[t]
  # actually process all arcs ending t then propagate at end; easier below
  for sc,wi,s,e in byend.get(t,[]):
   cand=dp[s]+sc-wip
   if cand>dp[t+1]:dp[t+1]=cand;bw[t+1]=wi;bp[t+1]=s
  if dp[t]>dp[t+1]:dp[t+1]=dp[t];bw[t+1]=-1;bp[t+1]=t
 # backtrace
 ev=[];q=T
 while q>0:
  wi=int(bw[q])
  if wi<0:q=int(bp[q]) if bp[q]>=0 else q-1;continue
  s=int(bp[q]);e=q-1;ev.append((wi,s,e));q=s
 ev.reverse();return dp[T],ev
for oracle in [False,True]:
 arcs=extract(K,oracle)
 print('oracle',oracle,'narcs',len(arcs))
 for wip in [0,2,5,10]:
  sc,ev=decode(arcs,wip)
  print('wip',wip,'score',round(sc,2),'events',[(v[w],s,e) for w,s,e in ev])
 if oracle:
  refs=pickle.load(open('/tmp/fleurs-cont-validation-fullrefs.pkl','rb'))['rows'][0]
  print('oracle correct arcs')
  for w,a,b in refs:
   if w in vi:
    zz=[z for z in arcs if z[1]==vi[w]]
    print(w,sorted(zz,reverse=True)[:2])
