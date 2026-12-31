import sys,json,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_teacher_rules as TM
import build_msw_speech_rules as SM
from build_rule_artifacts import readwav
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl')
art=json.load(open('/tmp/rules-msw100-train80-segmental.json'))
z=np.load('/tmp/msw100-validation-score-matrices.npz',allow_pickle=True)
Ss=z['Ss'];St=z['St'];labs=[str(x) for x in z['labs']];true=[str(x) for x in z['true']];ids=[str(x) for x in z['ids']]
labeli={x['id']:k for k,x in enumerate(art['labels'])}
units=art['segmental_units'];lex=art['segmental_lexicon']
def unit_cost(frames,start,end,proto):
 L=end-start
 if L<=0:return 1e9
 if L==1:return ((frames[start]-proto[0])**2).mean()
 pos=np.linspace(0,L-1,len(proto));lo=np.floor(pos).astype(int);hi=np.minimum(lo+1,L-1);fr=pos-lo
 x=frames[start+lo]*(1-fr[:,None])+frames[start+hi]*fr[:,None]
 return ((x-proto)**2).mean()
def score(frames,seq):
 T=len(frames);U=len(seq);W=T+1;dp=np.full((U+1,W),1e18);dp[0,0]=0
 for ui,ux in enumerate(seq,1):
  unit=units[ux];proto=np.array(unit['frames']);mean=unit['duration_mean'];sd=unit['duration_std']
  lo=max(1,int(np.floor(mean-2*sd)));hi=int(np.ceil(mean+2*sd))+1
  for t in range(1,T+1):
   best=1e18
   for dur in range(lo,min(hi,t)+1):
    p=t-dur;prev=dp[ui-1,p]
    if prev<1e17:
     c=unit_cost(frames,p,t,proto);dz=(dur-mean)/sd;tot=prev+c+.3*dz*dz
     if tot<best:best=tot
   dp[ui,t]=best
 return dp[U,T]/U
out=[];t0=time.time()
for ri in range(80):
 row=next(x for x in rows if x['id']==ids[ri] and x['split']=='validation')
 f,a,b=TM.uv_detail_loose_energy(readwav(row['path']))
 Zs=(Ss[ri]-Ss[ri].mean())/(Ss[ri].std()+1e-9);Zt=(St[ri]-St[ri].mean())/(St[ri].std()+1e-9);Z=.7*Zs+.3*Zt
 cand=np.argsort(Z)[:5]
 scores=[]
 for ci in cand:
  lab=labs[ci];li=labeli[lab];scores.append(score(f,lex[li]))
 out.append({'i':ri,'true':true[ri],'cand':[labs[x] for x in cand],'scores':scores,'hybrid':labs[cand[0]],'segpick':labs[cand[int(np.argmin(scores))]]})
print('first80 hybrid correct',sum(x['hybrid']==x['true'] for x in out),'segpick correct',sum(x['segpick']==x['true'] for x in out),'trueintop5',sum(x['true'] in x['cand'] for x in out),'seconds',time.time()-t0)
for x in out[:20]:print(x)
