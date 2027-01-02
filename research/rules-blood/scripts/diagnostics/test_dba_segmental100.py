import sys,json,numpy as np,time,collections
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_teacher_rules as TM
import build_msw_speech_rules as SM
from build_rule_artifacts import readwav
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl');byid={x['id']:x for x in rows}
art=json.load(open('/tmp/rules-msw100-train80-teacher-compositional.json'))
units={k:{'frames':np.array(v['frames']),'duration_mean':float(len(v['frames'])),'duration_std':max(2.0,.3*len(v['frames']))} for k,v in art['units'].items()}
lex={x['label']:x['unit_keys'] for x in art['lexicon']}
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
  if k not in units:return 1e9
  unit=units[k];proto=unit['frames'];mean=unit['duration_mean'];sd=unit['duration_std'];lo=max(1,int(np.floor(mean-2*sd)));hi=int(np.ceil(mean+2*sd))+1
  for t in range(1,T+1):
   best=1e18
   for dur in range(lo,min(hi,t)+1):
    p=t-dur;prev=dp[ui-1,p]
    if prev<1e17:
     c=unit_cost(frames,p,t,proto);dz=(dur-mean)/sd;tot=prev+c+.3*dz*dz
     if tot<best:best=tot
   dp[ui,t]=best
 return dp[U,T]/U
z=np.load('/tmp/msw100-validation-score-matrices.npz',allow_pickle=True);Ss=z['Ss'];St=z['St'];labs=[str(x) for x in z['labs']];true=[str(x) for x in z['true']];ids=[str(x) for x in z['ids']]
outs=[];t0=time.time()
for ri in range(120):
 row=byid[ids[ri]];f,a,b=TM.uv_detail_loose_energy(readwav(row['path']))
 Zs=(Ss[ri]-Ss[ri].mean())/(Ss[ri].std()+1e-9);Zt=(St[ri]-St[ri].mean())/(St[ri].std()+1e-9);Z=.7*Zs+.3*Zt;cand=np.argsort(Z)[:5]
 ss=[score(f,lex[labs[ci]]) for ci in cand]
 outs.append({'true':true[ri],'cand':[labs[x] for x in cand],'scores':ss,'pick':labs[cand[int(np.argmin(ss))]],'hybrid':labs[cand[0]]})
print('first120 hybrid',sum(x['hybrid']==x['true'] for x in outs),'dbasegpick',sum(x['pick']==x['true'] for x in outs),'true top5',sum(x['true'] in x['cand'] for x in outs),'sec',time.time()-t0)
c=collections.Counter()
for x in outs:
 if x['true'] in x['cand']:
  ti=x['cand'].index(x['true']);ranks=sorted(range(5),key=lambda i:x['scores'][i]);c[ranks.index(ti)+1]+=1
print('true dba rank',c)
for x in outs[:10]:print(x)
