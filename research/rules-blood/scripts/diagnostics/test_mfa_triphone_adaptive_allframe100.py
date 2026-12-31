# All-frame class-balanced covariance ridge for compositional triphone×3 posterior.
# Uses every supervised frame instead of discarding data, while preserving balanced class loss.
import sys,json,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_teacher_rules as B
from build_rule_artifacts import readwav
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.decomposition import PCA
from numba import njit,prange
fc=pickle.load(open('/tmp/msw100-flux-frame-cache.pkl','rb'));tp=pickle.load(open('/tmp/msw100-mfa-uniform-phone-targets.pkl','rb'));rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');train=[x for x in rows if x['split']=='train'];byid={x['id']:x for x in train};art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-pieces-compositional.json'));segbyid={r['id']:r for r in art['provenance']['used_rows']};pron=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'];phases=3;mode='tri';pcadim=64;alpha=10.0
order=[]
for x in rows:
 if x['split']!='train' or x['id'] not in segbyid:continue
 for key,fa,fb in segbyid[x['id']]['segments']:
  for f in range(fa,fb):order.append((x['id'],f))
def rowdata(rid):
 x=byid[rid];phones=[p.casefold() for p in pron[x['label']]['phones']];pos=tp['postargets'][rid];bypos={}
 for f,u in pos.items():bypos.setdefault(u,[]).append(f)
 return phones,pos,{u:sorted(v) for u,v in bypos.items()}
def tri_base(phones,u):
 p=phones[u];l='<w>' if u==0 else phones[u-1];r='</w>' if u+1==len(phones) else phones[u+1];return l+'|'+p+'|'+r
rawd={}
for rid in {r for r,f in order}:
 phones,pos,bypos=rowdata(rid)
 for u,arr in bypos.items():rawd.setdefault(tri_base(phones,u),[]).append(len(arr))
nph={k:max(1,min(5,int(round(float(np.median(v))/2.5)))) for k,v in rawd.items()}
def keys_for(rid):
 phones,pos,bypos=rowdata(rid);out={}
 for f,u in pos.items():
  bk=tri_base(phones,u);arr=bypos[u];pc=nph[bk];rel=(f-arr[0])/max(1,len(arr));q=min(pc-1,int(rel*pc));out[f]=bk+'#p'+str(q)
 return out
def seqfor(lab,ni):
 phones=[p.casefold() for p in pron[lab]['phones']];out=[]
 for u,p in enumerate(phones):
  bk=tri_base(phones,u)
  for q in range(nph.get(bk,1)):out.append(ni.get(bk+'#p'+str(q),0))
 return out
def basefor(x):return B.uv_detail(readwav(x['path']),'uv','cep-energy')[0]
def addwin(base,f,past=10,future=10):
 pad=np.pad(base,((past,future),(0,0)),mode='edge');cc=max(0,min(len(base)-1,f))+past
 return pad[cc-past:cc+future+1].reshape(-1)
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
def evalseq(E,El,seqids,slens,starts):
 out=np.empty((len(El),len(slens)))
 for ii in prange(len(El)):
  n=El[ii]
  for j in range(len(slens)):
   m=slens[j];cost=np.empty((n,m))
   for a in range(n):
    for b in range(m):cost[a,b]=E[ii,a,seqids[starts[j]+b]]
   out[ii,j]=gdtw(cost)
 return out
def pack(xs):
 lens=np.array([len(x) for x in xs]);m=max(lens);d=xs[0].shape[1];arr=np.zeros((len(xs),m,d),dtype=np.float32)
 for i,x in enumerate(xs):arr[i,:len(x)]=x
 return arr,lens
kc={rid:keys_for(rid) for rid in {r for r,f in order}};names=sorted({k for kk in kc.values() for k in kk.values()});ni={k:i for i,k in enumerate(names)};y=np.array([ni[kc[rid][f]] for rid,f in order],dtype=np.int32);N=len(y);K=len(names);print('classes',K,'frames',N,flush=True)
# unsupervised input transform fitted on a large deterministic subset, not a tiny class cap
sub=np.arange(0,N,3);xs=StandardScaler().fit(fc['X'][sub].astype(np.float32));xp=PCA(n_components=pcadim,random_state=0).fit(xs.transform(fc['X'][sub].astype(np.float32)));poly=PolynomialFeatures(degree=2,include_bias=False);qdim=len(poly.fit_transform(xp.transform(xs.transform(fc['X'][:2].astype(np.float32))))[0])+1
cnt=np.bincount(y,minlength=K).astype(np.float64);cw=(N/(K*np.maximum(cnt,1))).astype(np.float64);print('qdim',qdim,'weight range',cw.min(),cw.max(),flush=True)
t0=time.time();xtx=np.zeros((qdim,qdim),dtype=np.float64);xty=np.zeros((qdim,K),dtype=np.float64);chunk=5000
for st in range(0,N,chunk):
 en=min(N,st+chunk);X=fc['X'][st:en].astype(np.float32);Q=poly.transform(xp.transform(xs.transform(X))).astype(np.float64);Q=np.concatenate([Q,np.ones((en-st,1))],axis=1);w=cw[y[st:en]];Qw=Q*w[:,None];xtx+=Q.T@Qw
 yy=y[st:en]
 for c in np.unique(yy):
  z=Qw[yy==c].sum(0);xty[:,c]+=z
 if st%100000==0:print('cov',st,'sec',time.time()-t0,flush=True)
xtx.flat[::qdim+1]+=alpha;coef=np.linalg.solve(xtx,xty);print('fit sec',time.time()-t0,flush=True)
# calibration on deterministic balanced sample (up to 80/class)
per=80;ixs=[]
for c in range(K):
 ix=np.where(y==c)[0]
 if len(ix)>per:ix=ix[np.linspace(0,len(ix)-1,per).round().astype(int)]
 if len(ix):ixs.append(ix)
ix=np.sort(np.concatenate(ixs));P=[]
for st in range(0,len(ix),10000):
 ii=ix[st:st+10000];Q=poly.transform(xp.transform(xs.transform(fc['X'][ii].astype(np.float32)))).astype(np.float64);Q=np.concatenate([Q,np.ones((len(ii),1))],axis=1);P.append(Q@coef)
P=np.concatenate(P,axis=0);mu=P.mean(0);sd=P.std(0)+1e-6
labs=sorted(pron);seqs=[seqfor(x,ni) for x in labs];starts=np.zeros(len(seqs),dtype=np.int64);flat=[]
for j,s in enumerate(seqs):starts[j]=len(flat);flat.extend(s)
seqids=np.array(flat,dtype=np.int64);slens=np.array([len(x) for x in seqs],dtype=np.int64);val=[x for x in rows if x['split']=='validation'];true=np.array([x['label'] for x in val]);labix=np.array([labs.index(x) for x in true]);Zs=[]
for x in val:
 base=basefor(x);W=np.array([addwin(base,f) for f in range(len(base))],dtype=np.float32);Q=poly.transform(xp.transform(xs.transform(W))).astype(np.float64);Q=np.concatenate([Q,np.ones((len(W),1))],axis=1);Zs.append(((Q@coef-mu)/sd).astype(np.float32))
E,El=pack([-z for z in Zs]);S=evalseq(E,El,seqids,slens,starts);acc=np.mean(np.argmin(S,1)==labix);top5=np.mean([labix[i] in np.argsort(S[i])[:5] for i in range(len(S))]);print('mfa adaptive-triphone uniform-allframe validation',acc,'top5',top5,'sec',time.time()-t0,flush=True);np.savez('/tmp/msw100-symbolic-mfa-adtriphase-uniform-allframe-validation.npz',S=S,labs=np.array(labs),true=true)
pickle.dump({'scaler':xs,'input_pca':xp,'poly':poly,'coef':coef,'mean':mu,'std':sd,'names':names},open('/tmp/msw100-symbolic-mfa-adtriphase-uniform-allframe-model.pkl','wb'))
