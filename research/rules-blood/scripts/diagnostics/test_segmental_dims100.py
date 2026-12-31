# Quick validation-only diagnostic: which explicit feature dimensions make token-group segmental evidence discriminative?
exec(open('/tmp/test_segmental_rerank100.py').read().split("out=[];t0=time.time()")[0])
import time,collections
# override score to use dims
def unit_cost_d(frames,start,end,proto,dims):
 L=end-start
 if L<=0:return 1e9
 if L==1:return ((frames[start,dims]-proto[0,dims])**2).mean()
 pos=np.linspace(0,L-1,len(proto));lo=np.floor(pos).astype(int);hi=np.minimum(lo+1,L-1);fr=pos-lo
 x=frames[start+lo]*(1-fr[:,None])+frames[start+hi]*fr[:,None]
 return ((x[:,dims]-proto[:,dims])**2).mean()
def score_d(frames,seq,dims):
 T=len(frames);U=len(seq);W=T+1;dp=np.full((U+1,W),1e18);dp[0,0]=0
 for ui,ux in enumerate(seq,1):
  unit=units[ux];proto=np.array(unit['frames']);mean=unit['duration_mean'];sd=unit['duration_std']
  lo=max(1,int(np.floor(mean-2*sd)));hi=int(np.ceil(mean+2*sd))+1
  for t in range(1,T+1):
   best=1e18
   for dur in range(lo,min(hi,t)+1):
    p=t-dur;prev=dp[ui-1,p]
    if prev<1e17:
     c=unit_cost_d(frames,p,t,proto,dims);dz=(dur-mean)/sd;tot=prev+c+.3*dz*dz
     if tot<best:best=tot
   dp[ui,t]=best
 return dp[U,T]/U
cache=[]
for ri in range(80):
 row=next(x for x in rows if x['id']==ids[ri] and x['split']=='validation')
 f,a,b=TM.uv_detail_loose_energy(readwav(row['path']))
 Zs=(Ss[ri]-Ss[ri].mean())/(Ss[ri].std()+1e-9);Zt=(St[ri]-St[ri].mean())/(St[ri].std()+1e-9);Z=.7*Zs+.3*Zt
 cand=np.argsort(Z)[:5];cache.append((f,cand))
masks={'all15':np.arange(15),'cep13':np.arange(13),'cep1_5':np.arange(1,6),'cep0_5':np.arange(0,6),'cep_noenergy':np.arange(13),'cep_energy':np.arange(14),'cep5plus_energy':np.r_[0:5,13],'cep5plus_both':np.r_[0:5,13,14],'highcep':np.arange(5,13)}
t0=time.time()
for name,dims in masks.items():
 rr=[];pickcorr=0;hybcorr=0;top=0
 for ri,(f,cand) in enumerate(cache):
  ss=[]
  for ci in cand:ss.append(score_d(f,lex[labeli[labs[ci]]],dims))
  pick=int(np.argmin(ss));pickcorr+=labs[cand[pick]]==true[ri];hybcorr+=labs[cand[0]]==true[ri];top+=true[ri] in [labs[x] for x in cand]
  if true[ri] in [labs[x] for x in cand]:
   ti=list(cand).index(labs.index(true[ri])) if true[ri] in labs else -1
   # simpler by candidate labels
   ti=[labs[x] for x in cand].index(true[ri]);ranks=sorted(range(5),key=lambda j:ss[j]);rr.append(ranks.index(ti)+1)
 print(name,'pick',pickcorr,'hyb',hybcorr,'truerank',collections.Counter(rr),'secs',time.time()-t0)
