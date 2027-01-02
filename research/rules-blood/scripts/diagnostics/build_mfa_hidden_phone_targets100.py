# Build teacher-hidden-guided compositional MFA phone frame targets.
# Offline research only: hidden encoder states supervise monotonic segmentation; runtime target inventory is symbolic phones.
import sys,json,pickle,numpy as np,time,os
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
from sklearn.decomposition import PCA
import multiprocessing as mp
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');train=[x for x in rows if x['split']=='train'];art=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/artifacts/rules-msw100-alltrain-pieces-compositional.json'));segbyid={r['id']:r for r in art['provenance']['used_rows']};pron=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'];trace='/tmp/msw-teacher-traces-msw100-alltrain-activations/beam1/train0'
def hfile(rid):return f'{trace}/{rid}-encoder_output.f32bin'
def loadH(rid):return np.fromfile(hfile(rid),dtype=np.float32).reshape((-1,512))
def hinterp(H,a,f,offset=-22.0):
 x=(f+a-offset)/4.0
 if x<=0:return H[0]
 if x>=len(H)-1:return H[-1]
 q=int(np.floor(x));r=x-q;return H[q]*(1-r)+H[q+1]*r
def phone_weight(p):
 if p.endswith('ː'):return 1.9
 if p in {'a','e','i','o','u','ɨ','ə','ɐ','ɪ','ʊ','ɛ'}:return 1.55
 if p in {'ʂ','ʐ','ɕ','ç','x','f','s','sʲ','z','zʲ','s̪','z̪'}:return 1.25
 return 1.0
# PCA on hidden states sampled across full words
t0=time.time();sample=[]
for x in train[::max(1,len(train)//1500)]:
 if x['id'] not in segbyid or not os.path.exists(hfile(x['id'])):continue
 H=loadH(x['id']);r=segbyid[x['id']];a=r['trim'][0];fa=min(z[1] for z in r['segments']);fb=max(z[2] for z in r['segments'])
 for f in range(fa,fb,2):sample.append(hinterp(H,a,f))
 if len(sample)>120000:break
pca=PCA(n_components=64,random_state=0).fit(np.array(sample,dtype=np.float32));print('pca sample',len(sample),'sec',time.time()-t0,flush=True)
def segrow(args):
 xi,x=args;rid=x['id']
 if rid not in segbyid or not os.path.exists(hfile(x['id'])):return xi,{},'missing'
 H0=loadH(rid);H=pca.transform(H0.astype(np.float32)).astype(np.float32);r=segbyid[rid];a=r['trim'][0];fa=min(z[1] for z in r['segments']);fb=max(z[2] for z in r['segments']);phones=[p.casefold() for p in pron[x['label']]['phones']];n=len(phones);L=fb-fa
 if L<n+2:return xi,{},'short'
 Z=np.array([hinterp(H,a,f) for f in range(fa,fb)],dtype=np.float32);Z=Z/(np.sqrt((Z*Z).sum(1,keepdims=True))+1e-6)
 weights=np.array([phone_weight(p) for p in phones],dtype=np.float32);edges=np.rint(np.concatenate([[0],np.cumsum(weights)/weights.sum()*L])).astype(int);edges[0]=0;edges[-1]=L
 # enforce non-empty initial segments
 for i in range(1,n):edges[i]=max(edges[i],edges[i-1]+1)
 for i in range(n-1,0,-1):edges[i]=min(edges[i],edges[i+1]-1)
 bounds=edges.copy()
 for it in range(3):
  templ=[]
  for u in range(n):
   z=Z[bounds[u]:bounds[u+1]];mu=z.mean(0) if len(z) else Z[min(L-1,u)];templ.append(mu/(np.sqrt((mu*mu).sum())+1e-6))
  T=np.array(templ,dtype=np.float32);C=-(Z@T.T);pref=np.zeros((n,L+1),dtype=np.float32)
  for u in range(n):pref[u,1:]=np.cumsum(C[:,u])
  dp=np.full((n+1,L+1),1e9,dtype=np.float32);bp=np.zeros((n+1,L+1),dtype=np.int16);dp[0,0]=0
  for u in range(1,n+1):
   uu=u-1
   for t in range(u,L+1):
    # every phone consumes at least one feature frame
    vals=dp[u-1,u-1:t]+pref[uu,t]-pref[uu,u-1:t]
    s=int(np.argmin(vals))+u-1;dp[u,t]=vals[s-(u-1)];bp[u,t]=s
  nb=[0]*(n+1);nb[n]=L;t=L
  for u in range(n,0,-1):
   s=int(bp[u,t]);nb[u-1]=s;t=s
  nb[0]=0
  if any(nb[i]>=nb[i+1] for i in range(n)):break
  bounds=np.array(nb,dtype=int)
 if any(bounds[i]>=bounds[i+1] for i in range(n)):bounds=edges
 out={};posout={}
 for u,p in enumerate(phones):
  for f in range(fa+bounds[u],fa+bounds[u+1]):out[f]=p;posout[f]=u
 return xi,(out,posout),'ok'
if __name__=='__main__':
 with mp.get_context('fork').Pool(6) as p:res=p.map(segrow,list(enumerate(train)),chunksize=100)
 targets={};postargets={};stat={'ok':0,'short':0,'missing':0}
 for xi,out,st in sorted(res):
  stat[st]=stat.get(st,0)+1
  if out:targets[train[xi]['id']]=out[0];postargets[train[xi]['id']]=out[1]
 pickle.dump({'targets':targets,'postargets':postargets,'stats':stat,'pca':pca,'phone_weight':phone_weight},open('/tmp/msw100-mfa-hidden-phone-targets.pkl','wb'))
 print('rows',len(targets),'stats',stat,'sec',time.time()-t0,flush=True)
