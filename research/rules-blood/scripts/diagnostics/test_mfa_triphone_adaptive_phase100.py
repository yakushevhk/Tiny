# Duration-adaptive compositional triphone phases.
import sys,json,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_teacher_rules as B
from build_rule_artifacts import readwav
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from numba import njit,prange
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
# median aligned phone duration per exact triphone
raw={}
for rid in {r for r,f in order}:
 phones,pos,bypos=rowdata(rid)
 for u,arr in bypos.items():raw.setdefault(basekey(phones,u),[]).append(len(arr))
med={k:float(np.median(v)) for k,v in raw.items()}
def keys_for(rid,nph):
 phones,pos,bypos=rowdata(rid);out={}
 for f,u in pos.items():
  bk=basekey(phones,u);arr=bypos[u];pcount=nph[bk];rel=(f-arr[0])/max(1,len(arr));q=min(pcount-1,int(rel*pcount));out[f]=bk+'#p'+str(q)
 return out
def seqfor(lab,nph,ni):
 phones=[p.casefold() for p in pron[lab]['phones']];out=[]
 for u,p in enumerate(phones):
  bk=basekey(phones,u)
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
val=[x for x in rows if x['split']=='validation'];true=np.array([x['label'] for x in val])
def run(scale,maxph,pcadim=64):
 nph={k:max(1,min(maxph,int(round(v/scale)))) for k,v in med.items()};kc={rid:keys_for(rid,nph) for rid in {r for r,f in order}};names=sorted({k for kk in kc.values() for k in kk.values()});ni={k:i for i,k in enumerate(names)};y=np.array([ni[kc[rid][f]] for rid,f in order],dtype=np.int32)
 labs=sorted(pron);seqs=[seqfor(x,nph,ni) for x in labs];starts=np.zeros(len(seqs),dtype=np.int64);flat=[]
 for j,s in enumerate(seqs):starts[j]=len(flat);flat.extend(s)
 seqids=np.array(flat,dtype=np.int64);slens=np.array([len(x) for x in seqs],dtype=np.int64);labix=np.array([labs.index(x) for x in true]);cap=220000;per=max(20,cap//len(names));ixs=[]
 for c in range(len(names)):
  ix=np.where(y==c)[0]
  if len(ix)>per:ix=ix[np.linspace(0,len(ix)-1,per).round().astype(int)]
  if len(ix):ixs.append(ix)
 ix=np.sort(np.concatenate(ixs));Xfit=fc['X'][ix].astype(np.float32);yfit=y[ix];t0=time.time();print('adaptive tri scale',scale,'max',maxph,'classes',len(names),'samples',len(ix),'meanph',np.mean(list(nph.values())),flush=True)
 xs=StandardScaler().fit(Xfit);xp=PCA(n_components=pcadim,random_state=0).fit(xs.transform(Xfit));poly=PolynomialFeatures(degree=2,include_bias=False);m=Ridge(alpha=10).fit(poly.fit_transform(xp.transform(xs.transform(Xfit))),np.eye(len(names),dtype=np.float32)[yfit])
 P=m.predict(poly.transform(xp.transform(xs.transform(Xfit))));mu=P.mean(0);sd=P.std(0)+1e-6
 Zs=[]
 for x in val:
  base=basefor(x);W=np.array([addwin(base,f) for f in range(len(base))],dtype=np.float32);Zs.append(((poly.transform(xp.transform(xs.transform(W)))@m.coef_.T+m.intercept_-mu)/sd).astype(np.float32))
 E,El=pack([-z for z in Zs]);S=evalseq(E,El,seqids,slens,starts);acc=np.mean(np.argmin(S,1)==labix);top5=np.mean([labix[i] in np.argsort(S[i])[:5] for i in range(len(S))]);print('adaptive-triphone scale',scale,'max',maxph,'validation',acc,'top5',top5,'sec',time.time()-t0,flush=True);np.savez(f'/tmp/msw100-symbolic-mfa-adtri-s{scale}-m{maxph}-validation.npz',S=S,labs=np.array(labs),true=true)
for scale,maxph in [(2.5,4),(2.0,4),(2.5,5)]:run(scale,maxph)
