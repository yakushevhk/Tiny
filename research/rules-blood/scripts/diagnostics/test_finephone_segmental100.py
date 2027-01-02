import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
import build_msw_teacher_rules as TM
import build_msw_speech_rules as SM
from build_rule_artifacts import readwav
B.uv_detail=TM.uv_detail_loose_energy
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
byid={x['id']:x for x in rows}
pron=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))
art=json.load(open('/tmp/rules-msw100-train80-teacher-compositional.json'))
used=art['provenance']['used_rows']
VOW=set('a e ɛ i ɪ o u ʊ ɨ ə ɐ'.split())
def weight(ph):return 1.5 if ph in VOW else 1.0
def flux(base):
 out=np.zeros(len(base))
 if len(base)>2:
  d=base[2:]-base[:-2];out[1:-1]=np.sqrt((d*d).sum(1))
 return out
def subdivide(base,fa,fb,phones):
 n=len(phones);L=fb-fa
 if n<=1:return [(fa,fb,phones[0])]
 weights=np.array([weight(x) for x in phones],float);cum=np.cumsum(weights)/weights.sum()*L
 fl=flux(base);bounds=[]
 for k in range(1,n):
  cen=int(round(fa+cum[k-1]));lo=fa+k;hi=fb-(n-k)
  wl=max(lo,cen-3);wh=min(hi,cen+3)
  if wl>wh:q=max(lo,min(hi,cen))
  else:q=max(range(wl,wh+1),key=lambda z:fl[z])
  if bounds and q<=bounds[-1]:q=bounds[-1]+1
  q=max(fa+k,min(fb-(n-k),q));bounds.append(q)
 edges=[fa]+bounds+[fb];out=[]
 for k in range(n):out.append((int(edges[k]),int(edges[k+1]),phones[k]))
 return out
def resample(x,n=8):
 x=np.array(x)
 if len(x)==0:return np.zeros((n,15))
 if len(x)==1:return np.repeat(x,n,axis=0)
 pos=np.linspace(0,len(x)-1,n);lo=np.floor(pos).astype(int);hi=np.minimum(lo+1,len(x)-1);fr=pos-lo
 return x[lo]*(1-fr[:,None])+x[hi]*fr[:,None]
# extract
units={};rowcount=0;bad=0;t0=time.time();lexph={}
for u in used:
 row=byid[u['id']];pcm=readwav(row['path']);base,a,b=TM.uv_detail_loose_energy(pcm)
 pieces=u['pieces'];groups=B.phone_groups_for_pieces(row['text'],pieces,pron)
 fine=[]
 for pi,seg in enumerate(u['segments']):
  key,fa,fb=seg;group=groups[pi].split()
  for s,e,ph in subdivide(base,fa,fb,group):
   if e>s and e-s>=1:
    fine.append(ph.casefold());units.setdefault(ph.casefold(),[]).append({'frames':base[s:e],'row':row['id']})
 expected=pron['lexicon'][row['text']]['phones']
 if len(fine)==len(expected):rowcount+=1
 else:bad+=1
 lexph[row['label']]=[p.casefold() for p in expected]
print('extracted',rowcount,'bad',bad,'units',len(units),'sec',time.time()-t0)
# canonical stats
protos={}
for k,xs in units.items():
 arr=np.mean(np.stack([resample(z['frames']) for z in xs]),axis=0);lens=np.array([len(z['frames']) for z in xs],float)
 protos[k]={'frames':arr,'duration_mean':float(lens.mean()),'duration_std':float(lens.std()+1)}
# DP scorer copied
def unit_cost(frames,start,end,proto):
 L=end-start
 if L<=0:return 1e9
 if L==1:return ((frames[start]-proto[0])**2).mean()
 pos=np.linspace(0,L-1,len(proto));lo=np.floor(pos).astype(int);hi=np.minimum(lo+1,L-1);fr=pos-lo
 x=frames[start+lo]*(1-fr[:,None])+frames[start+hi]*fr[:,None]
 return ((x-proto)**2).mean()
def score(frames,seq):
 T=len(frames);U=len(seq);dp=np.full((U+1,T+1),1e18);dp[0,0]=0
 for ui,k in enumerate(seq,1):
  unit=protos[k];proto=unit['frames'];mean=unit['duration_mean'];sd=unit['duration_std'];lo=max(1,int(np.floor(mean-2*sd)));hi=int(np.ceil(mean+2*sd))+1
  for t in range(1,T+1):
   best=1e18
   for dur in range(lo,min(hi,t)+1):
    p=t-dur;prev=dp[ui-1,p]
    if prev<1e17:
     c=unit_cost(frames,p,t,proto);dz=(dur-mean)/sd;tot=prev+c+.3*dz*dz
     if tot<best:best=tot
   dp[ui,t]=best
 return dp[U,T]/U
# first120 validation candidates
z=np.load('/tmp/msw100-validation-score-matrices.npz',allow_pickle=True);Ss=z['Ss'];St=z['St'];labs=[str(x) for x in z['labs']];true=[str(x) for x in z['true']];ids=[str(x) for x in z['ids']]
outs=[]
for ri in range(120):
 row=byid[ids[ri]];f,a,b=TM.uv_detail_loose_energy(readwav(row['path']))
 Zs=(Ss[ri]-Ss[ri].mean())/(Ss[ri].std()+1e-9);Zt=(St[ri]-St[ri].mean())/(St[ri].std()+1e-9);Z=.7*Zs+.3*Zt;cand=np.argsort(Z)[:5]
 ss=[]
 for ci in cand:
  ss.append(score(f,lexph[labs[ci]]))
 outs.append({'true':true[ri],'cand':[labs[x] for x in cand],'scores':ss,'pick':labs[cand[int(np.argmin(ss))]],'hybrid':labs[cand[0]]})
print('first120 hybrid',sum(x['hybrid']==x['true'] for x in outs),'finepick',sum(x['pick']==x['true'] for x in outs),'true top5',sum(x['true'] in x['cand'] for x in outs),'sec',time.time()-t0)
# true fine rank distribution
import collections
c=collections.Counter()
for x in outs:
 if x['true'] in x['cand']:
  order=np.argsort(x['scores']);pos=list(np.argsort(x['scores'])).index(x['cand'].index(x['true'])) if False else None
  ranks=sorted(range(5),key=lambda i:x['scores'][i]);c[ranks.index(x['cand'].index(x['true']))+1]+=1
print('true fine rank',c)
for x in outs[:15]:print(x)
# save prototype data lite for reuse
json.dump({'units':{k:{'frames':v['frames'].round(6).tolist(),'duration_mean':v['duration_mean'],'duration_std':v['duration_std'],'count':len(units[k])} for k,v in protos.items()},'lexicon':lexph,'rows':rowcount,'bad':bad},open('/tmp/finephone-segmental100-units.json','w'),ensure_ascii=False)
print('saved /tmp/finephone-segmental100-units.json')
