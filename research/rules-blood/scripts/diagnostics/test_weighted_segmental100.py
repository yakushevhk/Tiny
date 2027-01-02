import sys,json,numpy as np,time,collections
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_teacher_rules as TM
import build_msw_speech_rules as SM
import build_teacher_rules as B
from build_rule_artifacts import readwav
from build_segmental_verifier_artifact import resample
# extract raw units once
B.uv_detail=TM.uv_detail_loose_energy
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl');byid={x['id']:x for x in rows}
pron=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))
train=[x for x in rows if x['split']=='train']
t0=time.time();rawunits,lex0,used,missing=B.extract_segments(train,'/tmp/msw-teacher-traces-msw100-train80/beam1/train80',offset=-22,method='activation-center-flux',delta_mode='segment',unit_context='tri',normalize_mode='uv',feature_mode='cep-energy',unit_space='phones',pron=pron)
print('extracted units',len(rawunits),'sec',time.time()-t0,flush=True)
keys=sorted(rawunits);keyi={k:i for i,k in enumerate(keys)}
protos=[];within=[];counts=[];dm=[];ds=[]
for key in keys:
 xs=rawunits[key];st=np.stack([resample(z['frames']) for z in xs]);p=st.mean(0);protos.append(p)
 within.append(float(np.mean(np.var(st,axis=0))))
 lens=np.array([len(z['frames']) for z in xs],float);dm.append(float(lens.mean()));ds.append(float(lens.std()+1));counts.append(len(xs))
protos=np.array(protos);within=np.array(within);counts=np.array(counts);dm=np.array(dm);ds=np.array(ds)
# nearest flattened prototype distance
flat=protos.reshape(len(keys),-1);D=np.sqrt(((flat[:,None,:]-flat[None,:,:])**2).mean(2));np.fill_diagonal(D,1e9);nearest=D.min(1)
fisher=nearest/(np.sqrt(within)+1e-6);reliab=1/(np.sqrt(within)+1e-3)
# lexicon indices
labelseq={}
for lab,x in sorted(lex0.items()):
 base=[p.casefold() for p in x['unit_names']];kk=[(base[i-1] if i else '<w>')+'|'+base[i]+'|'+(base[i+1] if i+1<len(base) else '</w>') for i in range(len(base))]
 if all(k in keyi for k in kk):labelseq[lab]=[keyi[k] for k in kk]
# scoring
def unit_cost(frames,start,end,proto):
 L=end-start
 if L<=0:return 1e9
 if L==1:return ((frames[start]-proto[0])**2).mean()
 pos=np.linspace(0,L-1,len(proto));lo=np.floor(pos).astype(int);hi=np.minimum(lo+1,L-1);fr=pos-lo
 x=frames[start+lo]*(1-fr[:,None])+frames[start+hi]*fr[:,None]
 return ((x-proto)**2).mean()
def score(frames,seq,wts,normmode):
 T=len(frames);U=len(seq);dp=np.full((U+1,T+1),1e18);dp[0,0]=0
 for ui,ux in enumerate(seq,1):
  proto=protos[ux];mean=dm[ux];sd=ds[ux];lo=max(1,int(np.floor(mean-2*sd)));hi=int(np.ceil(mean+2*sd))+1;wt=wts[ux]
  for t in range(1,T+1):
   best=1e18
   for dur in range(lo,min(hi,t)+1):
    p=t-dur;prev=dp[ui-1,p]
    if prev<1e17:
     c=unit_cost(frames,p,t,proto)*wt;dz=(dur-mean)/sd;tot=prev+c+.3*dz*dz
     if tot<best:best=tot
   dp[ui,t]=best
 den=sum(wts[x] for x in seq) if normmode=='sumw' else U
 return dp[U,T]/den
z=np.load('/tmp/msw100-validation-score-matrices.npz',allow_pickle=True);Ss=z['Ss'];St=z['St'];labs=[str(x) for x in z['labs']];true=[str(x) for x in z['true']];ids=[str(x) for x in z['ids']]
cache=[]
for ri in range(100):
 row=byid[ids[ri]];f,a,b=TM.uv_detail_loose_energy(readwav(row['path']))
 Zs=(Ss[ri]-Ss[ri].mean())/(Ss[ri].std()+1e-9);Zt=(St[ri]-St[ri].mean())/(St[ri].std()+1e-9);Z=.7*Zs+.3*Zt;cand=np.argsort(Z)[:5];cache.append((ri,f,cand))
variants={'flat':np.ones(len(keys)),'fisher.5':fisher**.5,'fisher1':fisher,'fisher2':fisher**2,'reliab':reliab,'reliab2':reliab**2}
# normalize mean weight one to keep scale
for k in list(variants):
 if k!='flat':variants[k]=variants[k]/variants[k].mean()
for name,w in variants.items():
 for norm in ['u','sumw']:
  cc=collections.Counter();pickc=0;hybc=0;topn=0
  for ri,f,cand in cache:
   ss=[]
   for ci in cand:
    lab=labs[ci];ss.append(score(f,labelseq[lab],w,norm))
   pick=int(np.argmin(ss));pickc+=labs[cand[pick]]==true[ri];hybc+=labs[cand[0]]==true[ri];topn+=true[ri] in [labs[x] for x in cand]
   if true[ri] in [labs[x] for x in cand]:
    ti=[labs[x] for x in cand].index(true[ri]);ranks=sorted(range(5),key=lambda j:ss[j]);cc[ranks.index(ti)+1]+=1
  print(name,norm,'pick',pickc,'hyb',hybc,'rank',cc,'sec',time.time()-t0,flush=True)
print('within stats',np.percentile(within,[0,50,100]),'nearest',np.percentile(nearest,[0,50,100]),'fisher',np.percentile(fisher,[0,50,100]))
np.savez('/tmp/msw100-unit-weight-data.npz',keys=np.array(keys),within=within,nearest=nearest,fisher=fisher,reliab=reliab,counts=counts)
