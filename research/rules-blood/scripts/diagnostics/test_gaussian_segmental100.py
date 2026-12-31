# Validation-only probe: explicit diagonal Gaussian/mixture segmental unit costs.
# Transparent mean/variance/count statistics only; no neural inference.
import sys,json,numpy as np,time,collections,pickle
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_teacher_rules as TM
import build_msw_speech_rules as SM
from build_rule_artifacts import readwav
from build_segmental_verifier_artifact import resample
from sklearn.cluster import KMeans
rawunits,lex0=pickle.load(open('/tmp/msw100-rawunits-cache.pkl','rb'))
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl');byid={x['id']:x for x in rows}
keys=sorted(rawunits);keyi={k:i for i,k in enumerate(keys)}
t0=time.time();models={1:[],2:[],3:[]};dm=[];ds=[]
for key in keys:
 xs=rawunits[key];st=np.stack([resample(z['frames']) for z in xs]);flat=st.reshape(len(st),-1)
 for k in [1,2,3]:
  if k==1:assign=np.zeros(len(st),dtype=int)
  elif len(st)>=k*3:
   km=KMeans(k,random_state=0,n_init=4).fit(flat);assign=km.labels_
  else:assign=np.arange(len(st))%k
  clusters=[]
  for c in range(k):
   z=st[assign==c]
   if len(z)==0:z=st
   clusters.append({'mean':z.mean(0),'var':z.var(0)+.05,'prior':len(z)/len(st)})
  models[k].append(clusters)
 lens=np.array([len(z['frames']) for z in xs],float);dm.append(float(lens.mean()));ds.append(float(lens.std()+1))
dm=np.array(dm);ds=np.array(ds)
labelseq={}
for lab,x in sorted(lex0.items()):
 base=[p.casefold() for p in x['unit_names']];kk=[(base[i-1] if i else '<w>')+'|'+base[i]+'|'+(base[i+1] if i+1<len(base) else '</w>') for i in range(len(base))]
 if all(k in keyi for k in kk):labelseq[lab]=[keyi[k] for k in kk]
def interp(frames,start,end,n):
 L=end-start
 if L<=0:return None
 if L==1:return np.repeat(frames[start:start+1],n,axis=0)
 pos=np.linspace(0,L-1,n);lo=np.floor(pos).astype(int);hi=np.minimum(lo+1,L-1);fr=pos-lo
 return frames[start+lo]*(1-fr[:,None])+frames[start+hi]*fr[:,None]
def gammacost(x,clusters):
 # diagonal Gaussian NLL / dimensions, min or mixture approximated by logsumexp; constants cancel per position count
 vals=[]
 for cl in clusters:
  z=(x-cl['mean'])**2/cl['var']+np.log(cl['var'])
  vals.append(.5*z.mean()+np.log(max(1e-6,cl['prior']))*0.2)
 # use mixture logsumexp approximately; negative prior sign folded above, min is stable approximation
 return min(vals)
def score(frames,seq,k):
 T=len(frames);U=len(seq);dp=np.full((U+1,T+1),1e18);dp[0,0]=0
 for ui,ux in enumerate(seq,1):
  clusters=models[k][ux];mean=dm[ux];sd=ds[ux];lo=max(1,int(np.floor(mean-2*sd)));hi=int(np.ceil(mean+2*sd))+1;n=clusters[0]['mean'].shape[0]
  for t in range(1,T+1):
   best=1e18
   for dur in range(lo,min(hi,t)+1):
    p=t-dur;prev=dp[ui-1,p]
    if prev<1e17:
     x=interp(frames,p,t,n)
     if x is None:continue
     c=gammacost(x,clusters);dz=(dur-mean)/sd;tot=prev+c+.3*dz*dz
     if tot<best:best=tot
   dp[ui,t]=best
 return dp[U,T]/U
z=np.load('/tmp/msw100-validation-score-matrices.npz',allow_pickle=True);Ss=z['Ss'];St=z['St'];labs=[str(x) for x in z['labs']];true=[str(x) for x in z['true']];ids=[str(x) for x in z['ids']]
cache=[]
for ri in range(100):
 row=byid[ids[ri]];f,a,b=TM.uv_detail_loose_energy(readwav(row['path']))
 Zs=(Ss[ri]-Ss[ri].mean())/(Ss[ri].std()+1e-9);Zt=(St[ri]-St[ri].mean())/(St[ri].std()+1e-9);Z=.7*Zs+.3*Zt;cand=np.argsort(Z)[:5];cache.append((ri,f,cand))
for k in [1,2,3]:
 cc=collections.Counter();pickc=0;hybc=0
 for ri,f,cand in cache:
  ss=[]
  for ci in cand:ss.append(score(f,labelseq[labs[ci]],k))
  pick=int(np.argmin(ss));pickc+=labs[cand[pick]]==true[ri];hybc+=labs[cand[0]]==true[ri]
  if true[ri] in [labs[x] for x in cand]:
   ti=[labs[x] for x in cand].index(true[ri]);ranks=sorted(range(5),key=lambda j:ss[j]);cc[ranks.index(ti)+1]+=1
 print('k',k,'pick',pickc,'hyb',hybc,'rank',cc,'sec',time.time()-t0,flush=True)
