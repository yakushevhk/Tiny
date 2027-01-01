import pickle,numpy as np
x=pickle.load(open('/tmp/triecur-0-wip5-lms0-dpen0-hd1-ct1-occ0.1-adv0.pkl','rb'))
v=x['vocab'];vi={w:i for i,w in enumerate(v)};L=x['localnow'];S=x['startnow'];fc=x['fc'];pref=np.r_[0,np.cumsum(fc)]
# compute margins only finite; ranks per end by count better
M=np.full_like(L,1e30);stok=S>=0
idx=np.where(stok&(L<1e20))
# vector loop sparse enough? actually dense many. do per t
refs=pickle.load(open('/tmp/fleurs-cont-validation-fullrefs.pkl','rb'))['rows'][0]
print('correct local-margin rank near end')
for w,a,b in refs:
 if w not in vi:print(w,'missing');continue
 wi=vi[w];zz=[]
 for t in range(max(0,b-8),min(len(L),b+9)):
  st=int(S[t,wi]);lc=float(L[t,wi])
  if st<0 or lc>1e20:continue
  sc=float(pref[t+1]-pref[st]-lc)
  # rank only valid arcs at same end
  vals=[]
  for z in range(len(v)):
   st2=int(S[t,z]);lc2=float(L[t,z])
   if st2>=0 and lc2<1e20:vals.append(float(pref[t+1]-pref[st2]-lc2))
  rank=1+sum(q>sc for q in vals)
  zz.append((rank,t,st,sc))
 print(w,'ref',a,b,sorted(zz)[:3])
