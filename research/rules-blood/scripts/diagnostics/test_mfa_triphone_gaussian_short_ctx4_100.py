# Explicit triphone-phase Gaussian/mixture emission rules.
# No dense polynomial frame classifier: class emissions are diagonal Gaussians over central cep-energy frames.
import sys,json,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_teacher_rules as B
from build_rule_artifacts import readwav
from sklearn.cluster import KMeans
from numba import njit,prange
# Short-window high-resolution transient features appended to the exact base frontend.
def ext_detail(x):
 from msc_features import frames_from_pcm,speech_segment,CEP,cmvn,SR,HOP,FRAME_LEN
 raw=frames_from_pcm(x);tr,a,b=speech_segment(raw,rel=0.02,pad=6)
 z=cmvn(tr)[:,:CEP];sd=z.std(axis=0)+1e-6;base=z/sd
 w=np.array([1.0]*5+[0.55]*8);cep=base[:,:13]*w
 e=tr[:,CEP].astype(float);zc=tr[:,CEP+1].astype(float);e=(e-e.mean())/(e.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
 base=np.concatenate([cep,(0.5*e)[:,None],(0.5*zc)[:,None]],axis=1)
 # 10 ms window centered on each base frame; log band/total ratios and positive log-band flux.
 xx=np.asarray(x,dtype=np.float64);y=np.empty_like(xx);y[0]=xx[0];y[1:]=xx[1:]-0.97*xx[:-1]
 nfr=1+(len(xx)-FRAME_LEN)//HOP if len(xx)>=FRAME_LEN else 0
 n0=max(0,len(xx)//2)
 L=160;win=0.54-0.46*np.cos(2*np.pi*np.arange(L)/(L-1));freq=np.arange(L//2+1)*SR/L
 bounds=[(1000,2000),(2000,4000),(4000,6000),(6000,8000)];bp=np.zeros((nfr,4))
 for fr in range(nfr):
  cen=fr*HOP+FRAME_LEN//2;lo=cen-L//2;seg=np.zeros(L);sa=max(0,lo);sb=min(len(xx),lo+L)
  if sb>sa:seg[sa-lo:sb-lo]=y[sa:sb]
  sp=np.abs(np.fft.rfft(seg*win,L))**2
  tot=sp[(freq>=20)].sum()+1e-12
  for q,(lof,hif) in enumerate(bounds):bp[fr,q]=np.log((sp[(freq>=lof)&(freq<hif)].sum()+1e-12)/tot)
 flux=np.zeros((nfr,1));flux[1:,0]=np.maximum(bp[1:]-bp[:-1],0).sum(1)
 ext=np.concatenate([bp,flux],axis=1)[a:b]
 if len(ext)!=len(base):
  m=min(len(ext),len(base));base=base[:m];ext=ext[:m]
 for q in range(ext.shape[1]):ext[:,q]=(ext[:,q]-ext[:,q].mean())/(ext[:,q].std()+1e-6)
 return np.concatenate([base,ext],axis=1)
fc=pickle.load(open('/tmp/msw100-flux-frame-cache.pkl','rb'));tp=pickle.load(open('/tmp/msw100-mfa-uniform-phone-targets.pkl','rb'));rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');train=[x for x in rows if x['split']=='train'];byid={x['id']:x for x in train};art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-pieces-compositional.json'));segbyid={r['id']:r for r in art['provenance']['used_rows']};pron=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon']
order=[]
for x in rows:
 if x['split']!='train' or x['id'] not in segbyid:continue
 for key,fa,fb in segbyid[x['id']]['segments']:
  for f in range(fa,fb):order.append((x['id'],f))
def rowdata(rid):
 x=byid[rid];phones=[p.casefold() for p in pron[x['label']]['phones']];pos=tp['postargets'][rid];bypos={}
 for f,u in pos.items():bypos.setdefault(u,[]).append(f)
 return phones,pos,{u:sorted(v) for u,v in bypos.items()}
def basekey(phones,u):
 p=phones[u];l='<w>' if u==0 else phones[u-1];r='</w>' if u+1==len(phones) else phones[u+1];return l+'|'+p+'|'+r
# adaptive phases matching current best posterior target inventory
rawd={}
for rid in {r for r,f in order}:
 phones,pos,bypos=rowdata(rid)
 for u,arr in bypos.items():rawd.setdefault(basekey(phones,u),[]).append(len(arr))
nph={k:max(1,min(5,int(round(float(np.median(v))/2.5)))) for k,v in rawd.items()}
def framekey(phones,bypos,u,f):
 bk=basekey(phones,u);arr=bypos[u];pc=nph[bk];rel=(f-arr[0])/max(1,len(arr));q=min(pc-1,int(rel*pc));return bk+'#p'+str(q)
def seqfor(lab,ni):
 phones=[p.casefold() for p in pron[lab]['phones']];out=[]
 for u,p in enumerate(phones):
  bk=basekey(phones,u)
  for q in range(nph.get(bk,1)):out.append(ni.get(bk+'#p'+str(q),0))
 return out
# collect flat central frames per class directly from the exact runtime frontend.
# This avoids the hidden edge-duplication mismatch of the reusable flux cache.
classframes={}
for x in train:
 rid=x['id'];phones,posmap,bypos=rowdata(rid);inv={f:u for f,u in posmap.items()};lo=min(inv);hi=max(inv)+1;n=hi-lo
 base=ext_detail(readwav(x['path']))
 rawcentral=base[lo:hi].astype(np.float32)
 if len(rawcentral)!=n:continue
 pad=np.pad(rawcentral,((4,4),(0,0)),mode='edge');central=np.stack([np.concatenate([pad[z],pad[z+1],pad[z+2],pad[z+3],pad[z+4],pad[z+5],pad[z+6],pad[z+7],pad[z+8]]) for z in range(n)],axis=0)
 for z in range(n):
  f=lo+z;u=inv.get(f)
  if u is None:continue
  k=framekey(phones,bypos,u,f);classframes.setdefault(k,[]).append(central[z])
names=sorted(classframes);ni={k:i for i,k in enumerate(names)}
@njit(cache=True)
def gdtw(cost):
 n,m=cost.shape;dp=np.full((n+1,m+1),1e100);dp[0,0]=0.0
 for i in range(1,n+1):
  for j in range(1,m+1):
   best=dp[i-1,j]
   if dp[i,j-1]<best:best=dp[i,j-1]
   if dp[i-1,j-1]<best:best=dp[i-1,j-1]
   dp[i,j]=best+cost[i-1,j-1]
 return dp[n,m]/(n+m)
@njit(parallel=True,cache=True)
def evalcost(C,Cl,seqids,slens,starts):
 out=np.empty((len(Cl),len(slens)))
 for ii in prange(len(Cl)):
  n=Cl[ii]
  for j in range(len(slens)):
   m=slens[j];cost=np.empty((n,m))
   for a in range(n):
    for b in range(m):cost[a,b]=C[ii,a,seqids[starts[j]+b]]
   out[ii,j]=gdtw(cost)
 return out
@njit(cache=True)
def costrow(z,mu,ivar,logn,weights):
 K=mu.shape[0];out=np.empty((len(z),K),dtype=np.float32)
 for f in range(len(z)):
  for k in range(K):
   best=1e30
   for q in range(mu.shape[1]):
    c=0.0
    for d in range(z.shape[1]):
     x=z[f,d]-mu[k,q,d];c+=x*x*ivar[k,q,d]
     c+=logn[k,q,d]
    c=0.5*c-weights[k,q]
    if c<best:best=c
   out[f,k]=best
 return out
@njit(parallel=True,cache=True)
def allcosts(Zs,Zl,mu,ivar,logn,weights):
 maxl=Zs.shape[1];K=mu.shape[0];out=np.zeros((len(Zl),maxl,K),dtype=np.float32)
 for i in prange(len(Zl)):
  out[i,:Zl[i]]=costrow(Zs[i,:Zl[i]],mu,ivar,logn,weights)
 return out
def basefor(x):
 z=ext_detail(readwav(x['path']));pad=np.pad(z,((4,4),(0,0)),mode='edge');return np.stack([np.concatenate([pad[i],pad[i+1],pad[i+2],pad[i+3],pad[i+4],pad[i+5],pad[i+6],pad[i+7],pad[i+8]]) for i in range(len(z))],axis=0)
val=[x for x in rows if x['split']=='validation'];true=np.array([x['label'] for x in val]);labs=sorted(pron);labix=np.array([labs.index(x) for x in true]);seqs=[seqfor(x,ni) for x in labs];starts=np.zeros(len(seqs),dtype=np.int64);flat=[]
for j,s in enumerate(seqs):starts[j]=len(flat);flat.extend(s)
seqids=np.array(flat,dtype=np.int64);slens=np.array([len(x) for x in seqs],dtype=np.int64)
feats=[basefor(x) for x in val];maxl=max(len(x) for x in feats);Zs=np.zeros((len(feats),maxl,180),dtype=np.float32);Zl=np.array([len(x) for x in feats],dtype=np.int64)
for i,z in enumerate(feats):Zs[i,:len(z)]=z
for mix in [8]:
 t0=time.time();K=len(names);mu=np.zeros((K,mix,180),dtype=np.float32);var=np.ones((K,mix,180),dtype=np.float32);weights=np.zeros((K,mix),dtype=np.float32)
 for k in names:
  ki=ni[k];X=np.array(classframes[k],dtype=np.float32)
  if len(X)<=mix:
   cents=np.zeros((mix,180),dtype=np.float32);cents[:]=X.mean(0);lab=np.zeros(len(X),dtype=int)
  else:
   km=KMeans(n_clusters=mix,n_init=3,random_state=0).fit(X);cents=km.cluster_centers_.astype(np.float32);lab=km.labels_
  for q in range(mix):
   z=X[lab==q] if len(X)>mix else X
   if len(z)==0:z=X
   mu[ki,q]=z.mean(0);var[ki,q]=z.var(0)+0.03;weights[ki,q]=np.log(len(z)/len(X)+1e-6)
 ivar=1/var;logn=np.log(var);weights=weights.astype(np.float32);print('mix',mix,'cluster sec',time.time()-t0,flush=True)
 C=allcosts(Zs,Zl,mu,ivar,logn,weights);S=evalcost(C,Zl,seqids,slens,starts);acc=np.mean(np.argmin(S,1)==labix);top5=np.mean([labix[i] in np.argsort(S[i])[:5] for i in range(len(S))]);print('gaussian mix',mix,'validation',acc,'top5',top5,'sec',time.time()-t0,flush=True);np.savez(f'/tmp/msw100-explicit-triphone-gaussian-correcttrim-short-ctx4-mix{mix}-validation.npz',S=S,labs=np.array(labs),true=true)
 pickle.dump({'names':names,'mu':mu,'var':var,'weights':weights,'nphases':nph},open(f'/tmp/msw100-triphone-gaussian-correcttrim-short-ctx4-mix{mix}.pkl','wb'))
