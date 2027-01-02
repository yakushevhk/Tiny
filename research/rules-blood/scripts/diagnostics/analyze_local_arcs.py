import pickle,numpy as np
x=pickle.load(open('/tmp/triecur-0-wip5-lms0-dpen0-hd1-ct1-occ0.1-adv0.pkl','rb'))
v=x['vocab'];vi={w:i for i,w in enumerate(v)};L=x['localnow'];S=x['startnow'];fc=x['fc']
pref=np.r_[0,np.cumsum(fc)]
refs=pickle.load(open('/tmp/fleurs-cont-validation-fullrefs.pkl','rb'))['rows'][0]
def score(w,t):
 wi=vi[w];st=int(S[t,wi]);lc=float(L[t,wi])
 if st<0 or lc>1e20:return None
 return float(pref[t+1]-pref[st]-lc),st,lc
print('correct near end+-8')
for w,a,b in refs:
 if w not in vi:print(w,'missing');continue
 zz=[]
 for t in range(max(0,b-8),min(len(L),b+9)):
  z=score(w,t)
  if z:zz.append((z[0],t,z[1],z[2]))
 print(w,'ref',a,b,sorted(zz,reverse=True)[:3])
print('\ntop local arcs in regions')
for lo,hi in [(20,110),(280,360),(540,630)]:
 arr=[]
 for t in range(lo,hi):
  for wi in range(len(v)):
   lc=L[t,wi]
   if lc<1e20:
    st=int(S[t,wi]);sc=float(pref[t+1]-pref[st]-lc)
    if sc>-20:arr.append((sc,v[wi],st,t,lc))
 for z in sorted(arr,reverse=True)[:20]:print(tuple(round(q,2) if isinstance(q,float) else q for q in z))
