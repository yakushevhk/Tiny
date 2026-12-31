# Build hidden-refined adaptive phase supervision.
# Offline teacher analysis: segmental k-means monotonic partitioning in PCA64 teacher-hidden space.
import sys,json,pickle,numpy as np,time,os
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
from sklearn.decomposition import PCA
import multiprocessing as mp
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');train=[x for x in rows if x['split']=='train'];art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-pieces-compositional.json'));segbyid={r['id']:r for r in art['provenance']['used_rows']};trace='/tmp/msw-teacher-traces-msw100-alltrain-activations/beam1/train0'
# duration-adaptive phase counts matching best uniform control
durs={}
for x in train:
 if x['id'] not in segbyid:continue
 for key,fa,fb in segbyid[x['id']]['segments']:durs.setdefault(key,[]).append(fb-fa)
med={k:float(np.median(v)) for k,v in durs.items()};nph={k:max(1,min(12,int(round(med[k]/2.5)))) for k in med}
def hfile(rid):return f'{trace}/{rid}-encoder_output.f32bin'
def loadH(rid):return np.fromfile(hfile(rid),dtype=np.float32).reshape((-1,512))
def hinterp(H,a,f,offset=-22.0):
 # inverse of feature_frame = output_frame*4 + offset - trim_start
 x=(f+a-offset)/4.0
 if x<=0:return H[0]
 if x>=len(H)-1:return H[-1]
 q=int(np.floor(x));r=x-q;return H[q]*(1-r)+H[q+1]*r
# PCA on sampled interpolated hidden states
t0=time.time();sample=[]
for x in train[::max(1,len(train)//1200)]:
 if x['id'] not in segbyid or not os.path.exists(hfile(x['id'])):continue
 H=loadH(x['id']);r=segbyid[x['id']];a=r['trim'][0]
 for key,fa,fb in r['segments']:
  for f in range(fa,fb,2):sample.append(hinterp(H,a,f))
  if len(sample)>90000:break
 if len(sample)>90000:break
pca=PCA(n_components=64,random_state=0).fit(np.array(sample,dtype=np.float32));print('pca sample',len(sample),'sec',time.time()-t0,flush=True)
def segment_hidden(args):
 xi,x=args;rid=x['id']
 if rid not in segbyid or not os.path.exists(hfile(rid)):return xi,[]
 H0=loadH(rid);H=(pca.transform(H0.astype(np.float32))).astype(np.float32);r=segbyid[rid];a=r['trim'][0];out=[]
 for key,fa,fb in r['segments']:
  L=fb-fa;n=nph.get(key,1)
  if L<2 or n<=1:
   for f in range(fa,fb):out.append((key,fa,fb,f,0))
   continue
  n=min(n,L);Z=np.array([hinterp(H,a,f) for f in range(fa,fb)],dtype=np.float32)
  # normalize for cosine-like squared distance on unit sphere
  Z=Z/(np.sqrt((Z*Z).sum(1,keepdims=True))+1e-6)
  bounds=np.linspace(0,L,n+1).round().astype(int)
  for it in range(3):
   templ=[]
   for u in range(n):
    z=Z[bounds[u]:bounds[u+1]];mu=z.mean(0) if len(z) else Z[min(L-1,u)];templ.append(mu/(np.sqrt((mu*mu).sum())+1e-6))
   T=np.array(templ,dtype=np.float32);C=-(Z@T.T) # frames x phases, lower is better
   pref=np.zeros((n,L+1),dtype=np.float32)
   for u in range(n):pref[u,1:]=np.cumsum(C[:,u])
   dp=np.full((n+1,L+1),1e9,dtype=np.float32);bp=np.zeros((n+1,L+1),dtype=np.int8);dp[0,0]=0
   for u in range(1,n+1):
    for t in range(u,L+1):
     best=1e9;bs=u-1;uu=u-1
     for s in range(u-1,t):
      val=dp[u-1,s]+pref[uu,t]-pref[uu,s]
      if val<best:best=val;bs=s
     dp[u,t]=best;bp[u,t]=bs
   nb=[0]*(n+1);nb[n]=L;t=L
   for u in range(n,0,-1):
    s=int(bp[u,t]);nb[u-1]=s;t=s
   nb[0]=0
   # fallback if degenerate
   if any(nb[i]>=nb[i+1] for i in range(n)):break
   bounds=np.array(nb,dtype=int)
  if any(bounds[i]>=bounds[i+1] for i in range(n)):bounds=np.linspace(0,L,n+1).round().astype(int)
  # if n was reduced because L<nph, still use phase indices 0..n-1
  for u in range(n):
   for f in range(fa+bounds[u],fa+bounds[u+1]):out.append((key,fa,fb,f,u))
 return xi,out
if __name__=='__main__':
 args=list(enumerate(train))
 with mp.get_context('fork').Pool(6) as p:res=p.map(segment_hidden,args,chunksize=100)
 allout=[]
 for xi,out in sorted(res):allout.extend(out)
 pickle.dump({'refs':allout,'nphases':nph,'median_durations':med,'pca':pca},open('/tmp/msw100-hidden-refined-phase-targets.pkl','wb'))
 print('refs',len(allout),'sec',time.time()-t0,flush=True)
