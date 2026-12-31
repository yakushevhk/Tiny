# Symbolic posterior over compositional MFA phones aligned by teacher-hidden monotonic segmentation.
import sys,json,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_teacher_rules as B
from build_rule_artifacts import readwav
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from numba import njit,prange
fc=pickle.load(open('/tmp/msw100-flux-frame-cache.pkl','rb'));tp=pickle.load(open('/tmp/msw100-mfa-hidden-phone-targets.pkl','rb'));rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');train=[x for x in rows if x['split']=='train'];art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-pieces-compositional.json'));segbyid={r['id']:r for r in art['provenance']['used_rows']};pron=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon']
# Reconstruct exact (row,frame) order of the reusable frame cache and align hidden-derived phone labels.
order=[]
for x in rows:
 if x['split']!='train' or x['id'] not in segbyid:continue
 for key,fa,fb in segbyid[x['id']]['segments']:
  for f in range(fa,fb):order.append((x['id'],f))
assert len(order)==len(fc['yt']) and all(order[i][0]==fc['row'][i] for i in range(0,len(order),997))
# fallback proportional labeling for rows too short for strictly nonempty hidden segmentation
def fallback_targets(x):
 r=segbyid[x['id']];fa=min(z[1] for z in r['segments']);fb=max(z[2] for z in r['segments']);phones=[p.casefold() for p in pron[x['label']]['phones']];n=len(phones);out={}
 for f in range(fa,fb):out[f]=phones[min(n-1,int((f-fa)*n/max(1,fb-fa)))]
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
names=[];ni={};y=[];miss=0
for rid,f in order:
 x=train[[z['id'] for z in train].index(rid)] if False else None
 # direct dictionary lookup avoids quadratic behavior in practice because rows are ordered
 # but labels are obtained below through the row-id map built once.
 pass
byid={x['id']:x for x in train}
for rid,f in order:
 x=byid[rid];tg=tp['targets'].get(rid)
 if tg is None:tg=fallback_targets(x);miss+=1
 ph=tg.get(f)
 if ph is None:
  # artifact piece intervals are contiguous, but tolerate endpoint rounding holes
  near=min(tg,key=lambda q:abs(q-f));ph=tg[near]
 if ph not in ni:ni[ph]=len(names);names.append(ph)
 y.append(ni[ph])
y=np.array(y,dtype=np.int32);print('mfa phones classes',len(names),'frames',len(y),'fallbackrows',miss,flush=True)
labs=[];seqs=[]
for lab in sorted(pron):
 labs.append(lab);seqs.append([ni.get(p.casefold(),0) for p in pron[lab]['phones']])
starts=np.zeros(len(seqs),dtype=np.int64);flat=[]
for j,s in enumerate(seqs):starts[j]=len(flat);flat.extend(s)
seqids=np.array(flat,dtype=np.int64);slens=np.array([len(x) for x in seqs],dtype=np.int64);val=[x for x in rows if x['split']=='validation'];true=np.array([x['label'] for x in val]);labix=np.array([labs.index(x) for x in true]);cap=220000;per=max(100,cap//len(names));ixs=[]
for c in range(len(names)):
 ix=np.where(y==c)[0]
 if len(ix)>per:ix=ix[np.linspace(0,len(ix)-1,per).round().astype(int)]
 if len(ix):ixs.append(ix)
ix=np.sort(np.concatenate(ixs));Xfit=fc['X'][ix].astype(np.float32);yfit=y[ix];t0=time.time();print('mfa phone samples',len(ix),flush=True)
xs=StandardScaler().fit(Xfit);xp=PCA(n_components=64,random_state=0).fit(xs.transform(Xfit));poly=PolynomialFeatures(degree=2,include_bias=False);m=Ridge(alpha=10).fit(poly.fit_transform(xp.transform(xs.transform(Xfit))),np.eye(len(names),dtype=np.float32)[yfit])
P=m.predict(poly.transform(xp.transform(xs.transform(Xfit))));mu=P.mean(0);sd=P.std(0)+1e-6
Zs=[]
for x in val:
 base=basefor(x);W=np.array([addwin(base,f) for f in range(len(base))],dtype=np.float32);Zs.append(((poly.transform(xp.transform(xs.transform(W)))@m.coef_.T+m.intercept_-mu)/sd).astype(np.float32))
E,El=pack([-z for z in Zs]);S=evalseq(E,El,seqids,slens,starts);acc=np.mean(np.argmin(S,1)==labix);top5=np.mean([labix[i] in np.argsort(S[i])[:5] for i in range(len(S))]);print('mfa-hidden-phone validation',acc,'top5',top5,'sec',time.time()-t0,flush=True);np.savez('/tmp/msw100-symbolic-mfa-phone-validation.npz',S=S,labs=np.array(labs),true=true)
pickle.dump({'scaler':xs,'input_pca':xp,'poly':poly,'ridge':m,'mean':mu,'std':sd,'names':names},open('/tmp/msw100-symbolic-mfa-phone-model.pkl','wb'))
