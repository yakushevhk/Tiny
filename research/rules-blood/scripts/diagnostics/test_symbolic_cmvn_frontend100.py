# Wide deterministic DSP frontend controls for symbolic posterior bridge.
# Tests whether 26-band/13-ceps frontend is the bottleneck versus richer explicit cepstra.
import sys,json,pickle,numpy as np,time,os
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
from build_rule_artifacts import readwav
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from numba import njit,prange
import multiprocessing as mp
SR=16000;FRAME_LEN=400;HOP=160;FFT_LEN=512;PREEMPH=.97
def hamming(n):return .54-.46*np.cos(2*np.pi*np.arange(n)/(n-1))
HAM=hamming(FRAME_LEN)
def melhz(f):return 2595*np.log10(1+f/700)
def hzmel(m):return 700*(10**(m/2595)-1)
def mel_filterbank(bands):
 freqs=np.arange(FFT_LEN//2+1)*SR/FFT_LEN;ms=np.linspace(melhz(20),melhz(8000),bands+2);cfs=hzmel(ms);fb=np.zeros((bands,FFT_LEN//2+1))
 for b in range(bands):
  l,c,r=cfs[b],cfs[b+1],cfs[b+2]
  for i,f in enumerate(freqs):
   if l<f<=c:fb[b,i]=(f-l)/(c-l)
   elif c<f<r:fb[b,i]=(r-f)/(r-c)
 return fb
def dct_matrix(bands,ncoeff):
 ii=np.arange(bands);return np.cos(np.pi/bands*(ii[None,:]+.5)*np.arange(ncoeff)[:,None])
_MATS={}
def frames_wide(x,bands,cep):
 x=np.asarray(x,dtype=np.float64)
 if len(x)<FRAME_LEN:return np.zeros((0,cep+2))
 y=np.empty_like(x);y[0]=x[0];y[1:]=x[1:]-PREEMPH*x[:-1]
 nfr=1+(len(x)-FRAME_LEN)//HOP;idx=np.arange(nfr)[:,None]*HOP+np.arange(FRAME_LEN)[None,:];fy=y[idx];raw=x[idx]
 zc=np.mean(raw[:,1:]*raw[:,:-1]<0,axis=1);ms=np.mean(raw*raw,axis=1)+1e-15
 spec=np.abs(np.fft.rfft(fy*HAM[None,:],FFT_LEN,axis=1))**2
 if (bands,cep) not in _MATS:_MATS[(bands,cep)]=(mel_filterbank(bands),dct_matrix(bands,cep))
 MEL,DCT=_MATS[(bands,cep)]
 le=np.log(np.maximum(spec@MEL.T,1e-12));cc=le@DCT.T
 return np.concatenate([cc,np.log(ms)[:,None],zc[:,None]],axis=1)
def speech_segment(feat,cep,rel=.08,pad=3,min_frames=4):
 if len(feat)==0:return feat,0,0
 e=feat[:,cep];thr=e.max()+np.log(rel);ids=np.where(e>=thr)[0]
 if len(ids)==0:return feat,0,len(feat)
 a=max(0,int(ids[0])-pad);b=min(len(feat),int(ids[-1])+pad+1)
 if b-a<min_frames:c=(a+b)//2;a=max(0,c-min_frames//2);b=min(len(feat),a+min_frames)
 return feat[a:b],a,b
def base_wide(x,bands,cep):
 raw=frames_wide(readwav(x['path']),bands,cep);tr,a,b=speech_segment(raw,cep);z=tr.copy();z[:,:cep]-=z[:,:cep].mean(0);sd=z[:,:cep].std(0)+1e-6;base=z[:,:cep] # mean-only control: no per-utterance variance scaling
 w=np.array([1.0]*5+[.55]*(cep-5));cepout=base*w;e=tr[:,cep].astype(float);zc=tr[:,cep+1].astype(float);e=(e-e.mean())/(e.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
 return np.concatenate([cepout,(.5*e)[:,None],(.5*zc)[:,None]],axis=1).astype(np.float32)
def job(args):
 i,x,bands,cep=args;return i,x['id'],x['label'],x['split'],base_wide(x,bands,cep)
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
def run(bands,cep,name):
 rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');use=[x for x in rows if x['split'] in ('train','validation')];t0=time.time()
 args=[(i,x,bands,cep) for i,x in enumerate(use)]
 with mp.get_context('fork').Pool(6) as p:results=p.map(job,args,chunksize=50)
 byid={rid:(lab,split,base) for i,rid,lab,split,base in results};print(name,'features rows',len(byid),'dim',next(iter(byid.values()))[2].shape[1],'sec',time.time()-t0,flush=True)
 art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-pieces-compositional.json'));segbyid={r['id']:r for r in art['provenance']['used_rows']}
 X=[];y=[]
 for x in rows:
  if x['split']!='train' or x['id'] not in segbyid or x['id'] not in byid:continue
  base=byid[x['id']][2]
  for key,fa,fb in segbyid[x['id']]['segments']:
   for f in range(fa,fb):X.append(addwin(base,f));y.append(key)
 names=sorted(set(y));ti={p:i for i,p in enumerate(names)};y=np.array([ti[z] for z in y]);X=np.array(X,dtype=np.float16);print(name,'supervised',X.shape,'units',len(names),'sec',time.time()-t0,flush=True)
 cap=180000;per=cap//len(names);ixs=[]
 for c in range(len(names)):
  ix=np.where(y==c)[0]
  if len(ix)>per:ix=ix[np.linspace(0,len(ix)-1,per).astype(int)]
  ixs.append(ix)
 ix=np.concatenate(ixs);rng=np.random.default_rng(1);rng.shuffle(ix);Xfit=X[ix].astype(np.float32);yfit=y[ix]
 xs=StandardScaler().fit(Xfit);xp=PCA(n_components=64,random_state=0).fit(xs.transform(Xfit));poly=PolynomialFeatures(degree=2,include_bias=False);m=Ridge(alpha=10).fit(poly.fit_transform(xp.transform(xs.transform(Xfit))),np.eye(len(names),dtype=np.float32)[yfit])
 P=m.predict(poly.transform(xp.transform(xs.transform(Xfit))));mu=P.mean(0);sd=P.std(0)+1e-6
 def scorebase(base):
  W=np.array([addwin(base,f) for f in range(len(base))],dtype=np.float32);return ((poly.transform(xp.transform(xs.transform(W)))@m.coef_.T+m.intercept_-mu)/sd).astype(np.float32)
 labs=[];seqs=[];mp2={p:i for i,p in enumerate(names)}
 for xw in sorted(art['lexicon'],key=lambda z:z['label']):labs.append(xw['label']);seqs.append([mp2.get(k,0) for k in xw['unit_keys']])
 starts=np.zeros(len(seqs),dtype=np.int64);flat=[]
 for j,s in enumerate(seqs):starts[j]=len(flat);flat.extend(s)
 seqids=np.array(flat,dtype=np.int64);slens=np.array([len(x) for x in seqs],dtype=np.int64)
 val=[x for x in rows if x['split']=='validation'];Zs=[]
 for x in val:Zs.append(scorebase(byid[x['id']][2]))
 E,El=pack([-z for z in Zs]);S=evalseq(E,El,seqids,slens,starts);true=np.array([x['label'] for x in val]);labix=np.array([labs.index(x) for x in true]);acc=np.mean(np.argmin(S,1)==labix);top5=np.mean([labix[i] in np.argsort(S[i])[:5] for i in range(len(S))])
 print(name,'validation',acc,'top5',top5,'sec',time.time()-t0,flush=True);np.savez('/tmp/msw100-symbolic-'+name+'-validation.npz',S=S,labs=np.array(labs),true=true)
 pickle.dump({'scaler':xs,'input_pca':xp,'poly':poly,'ridge':m,'mean':mu,'std':sd,'names':names,'bands':bands,'cep':cep},open('/tmp/msw100-symbolic-'+name+'-model.pkl','wb'))
run(26,13,'cmvn26c13-tri64bal')
