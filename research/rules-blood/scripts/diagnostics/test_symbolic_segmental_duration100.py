# Explicit segmental symbolic decoder with teacher-derived acoustic duration distributions.
# Compare with frame-DTW posterior decoding; no neural sequence model.
import sys,json,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_teacher_rules as B
from build_rule_artifacts import readwav
from numba import njit,prange
m=pickle.load(open('/tmp/msw100-symbolic-tri64bal-model.pkl','rb'));rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-pieces-compositional.json'));xs=m['scaler'];xp=m['input_pca'];poly=m['poly'];mu=m['mean'];sd=m['std'];names=m['names'];coef=m['ridge'].coef_;inter=m['ridge'].intercept_
def basefor(x):return B.uv_detail(readwav(x['path']),'uv','cep-energy')[0]
def addwin(base,f,past=10,future=10):
 pad=np.pad(base,((past,future),(0,0)),mode='edge');cc=max(0,min(len(base)-1,f))+past
 return pad[cc-past:cc+future+1].reshape(-1)
def scorebase(base):
 W=np.array([addwin(base,f) for f in range(len(base))],dtype=np.float32);return ((poly.transform(xp.transform(xs.transform(W)))@coef.T+inter-mu)/sd).astype(np.float32)
# duration statistics in 10ms feature frames per exact tri-context unit
vals={}
for r in art['provenance']['used_rows']:
 for key,fa,fb in r['segments']:vals.setdefault(key,[]).append(fb-fa)
allv=np.concatenate([np.array(v) for v in vals.values()]);gmu=float(np.mean(np.log(allv)));gvar=float(np.var(np.log(allv))+1e-3)
dur=np.zeros((len(names),2))
for i,k in enumerate(names):
 v=np.array(vals.get(k,[np.exp(gmu)]));lv=np.log(v);dur[i,0]=lv.mean();dur[i,1]=lv.var()+1e-3
@njit(cache=True)
def segsum(Z,seq,dmu,dvar,ldw,mode):
 # dp over units; mode 0 mean emission, mode 1 sum emission normalized by sqrt length
 n=len(Z);m=len(seq);inf=1e30;dp=np.full((m+1,n+1),inf);dp[0,0]=0.0
 for u in range(1,m+1):
  uu=seq[u-1]
  for t in range(1,n+1):
   best=inf
   for s in range(u-1,t):
    ln=t-s
    if ln<2 or ln>90:continue
    em=0.0
    for f in range(s,t):em += -Z[f,uu]
    if mode==0:em/=ln
    else:em/=np.sqrt(float(ln))
    lc=(np.log(float(ln))-dmu[uu])**2/dvar[uu]
    val=dp[u-1,s]+em+ldw*lc
    if val<best:best=val
   dp[u,t]=best
 return dp[m,n]
@njit(parallel=True,cache=True)
def evalall(E,El,seqmat,slens,dmu,dvar,ldw,mode):
 out=np.empty((len(El),len(slens)))
 for ii in prange(len(El)):
  n=El[ii]
  for j in range(len(slens)):
   seq=seqmat[j,:slens[j]];out[ii,j]=segsum(E[ii,:n],seq,dmu,dvar,ldw,mode)/(n+len(seq))
 return out
# fixed-size seq matrix
labs=[];seqlist=[]
for x in sorted(art['lexicon'],key=lambda z:z['label']):labs.append(x['label']);mp={p:i for i,p in enumerate(names)};seqlist.append([mp.get(k,0) for k in x['unit_keys']])
mx=max(map(len,seqlist));seqmat=np.zeros((len(seqlist),mx),dtype=np.int64)
for i,s in enumerate(seqlist):seqmat[i,:len(s)]=s
slens=np.array([len(x) for x in seqlist],dtype=np.int64);val=[x for x in rows if x['split']=='validation'];Zs=[]
for x in val:
 base=basefor(x);Z=scorebase(base);Zs.append(Z)
lens=np.array([len(z) for z in Zs]);d=Zs[0].shape[1];E=np.zeros((len(Zs),max(lens),d),dtype=np.float32)
for i,z in enumerate(Zs):E[i,:len(z)]=z
true=np.array([x['label'] for x in val]);labix=np.array([labs.index(x) for x in true]);t0=time.time()
for mode in [1]:
 for ldw in [.5,1,1.5,2]:
  S=evalall(E,lens,seqmat,slens,dur[:,0],dur[:,1],ldw,mode);acc=np.mean(np.argmin(S,1)==labix);top5=np.mean([labix[i] in np.argsort(S[i])[:5] for i in range(len(S))]);print('mode',mode,'ldw',ldw,'validation',acc,'top5',top5,'sec',time.time()-t0,flush=True)
  if mode==1 and ldw==1:np.savez('/tmp/msw100-symbolic-segmental-duration-validation.npz',S=S,labs=np.array(labs),true=true)
