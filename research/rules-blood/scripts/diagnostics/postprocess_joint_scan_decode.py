# Joint word-lattice decoder over explicit filler-normalized scan candidates.
# Unlike the earlier center-context verifier, bigram context is causal and comes
# from the decoded predecessor inside the same lattice path. Filler/gaps cost 0;
# scan scores are already acoustic gains relative to explicit filler.
import pickle,glob,json,os,collections,numpy as np
from functools import lru_cache
TAG=os.environ.get('OUTTAG','broadasc01subset')
targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])

lm=np.load(os.environ.get('LMFILE','/tmp/ruwiki-sparse-lm-top20000-alpha3.npz'),allow_pickle=True)
vocab=[str(x) for x in lm['vocab'].tolist()];vi={w:i for i,w in enumerate(vocab)};V=len(vocab);la=np.log(float(lm['alpha']))

EPARR=lm['edge_prev'];ENARR=lm['edge_next'];UNIARR=lm['unigram'];UPARR=lm['up'];ROWCONST=lm['rowconst']
keys=EPARR.astype(np.int64)*V+ENARR.astype(np.int64)
order=np.argsort(keys,kind='stable');skeys=keys[order];scost=lm['edge_cost'][order].astype(np.float32)

unicost={str(w):float(UNIARR[i]) for i,w in enumerate(lm['vocab'])}
rawuni=rawbi=rawprev=None
if os.environ.get('RAWFALLBACK','0')=='1':
 import collections,pickle as _p,math as _math
 rawuni=_p.load(open('/tmp/ruwiki-uni-fixed.pkl','rb'));rawbi=_p.load(open('/tmp/ruwiki-bi-fixed.pkl','rb'))
 try:rawprev=collections.Counter(_p.load(open('/tmp/ruwiki-bi-prev-fixed.pkl','rb')))
 except Exception:
  rawprev=collections.Counter()
  for (aa,bb),vv in rawbi.items():rawprev[aa]+=vv
 rawN=sum(rawuni.values());rawV=len(rawuni)+1
 def raw_uni_cost(w):return float(-_math.log((rawuni.get(w,0)+1)/(rawN+rawV)))
 def raw_pair_cost(a,b):
  aa=rawprev.get(a,0);return float(-_math.log((rawbi.get((a,b),0)+3.0*((rawuni.get(b,0)+1)/(rawN+rawV)))/(aa+3.0)))
def unigramcost(w):
 if w in unicost:return unicost[w]
 if rawuni is not None:return raw_uni_cost(w)
 return 25.0
@lru_cache(maxsize=None)
def outgoing(a):
 if a not in vi:return {}
 ia=vi[a];lo=np.searchsorted(skeys,ia*V);hi=np.searchsorted(skeys,(ia+1)*V)
 return {int(skeys[k]-ia*V):float(scost[k]) for k in range(lo,hi)}
def paircost(a,b):
 if a not in vi or b not in vi:
  if rawuni is not None:return raw_pair_cost(a,b)
  return 25.0
 ia,ib=vi[a],vi[b];row=outgoing(a)
 if ib in row:return row[ib]
 out=float(ROWCONST[ia]-la-np.log(UPARR[ib]))
 # Missing sparse outgoing rows are -inf, not free transitions. Use the raw
 # smoothed licensed-count fallback instead of an infinite cost-space reward.
 return out if np.isfinite(out) else (raw_pair_cost(a,b) if rawuni is not None else 25.0)
def ovlen(a,b):return max(0,min(a['finish'],b['finish'])-max(a['start'],b['start'])+1)
def overlap_frac(a,b):
 x=ovlen(a,b);return x/max(1,min(a['finish']-a['start']+1,b['finish']-b['start']+1))

rows={}
for p in sorted(glob.glob(f'/tmp/lattice-{TAG}-[0-9]*.pkl')):
 ii=int(p.rsplit('-',1)[1].split('.')[0]);rr=[]
 for z in pickle.load(open(p,'rb')):
  q=dict(z);q['ii']=ii;rr.append(q)
 rows[ii]=rr
# refs from beam metadata
BTAG=os.environ.get('BEAMTAG','asc01lowidx');refs={}

meta=pickle.load(open(f'/tmp/beammeta-{BTAG}.pkl','rb'))
for ii,x in meta.items():refs[ii]=x.get('refs',[])
# Target-free rows are only target-free for the original command set, not for
# common Russian function words that happen to be in that command lexicon. Use
# the licensed transcript as a casefold exact-token exclusion when measuring
# false accepts; otherwise rows containing genuine `это/что/было/...` are
# mislabeled as hallucinations.
import re as _re
try:
 _cont=[json.loads(x) for x in open('/tmp/fleurs-continuous-validation.jsonl',encoding='utf-8')]
 negative_true_words={ii:set(_re.findall(r'[а-яё]+',_cont[ii]['ref'].casefold())) for ii in range(len(_cont))}
except Exception:
 negative_true_words={}
RATEPEN=float(os.environ.get('RATEPEN','0'))

def dedup(rr,dl):
 # exact/near duplicates of the same word are scan-boundary variants; keep the best
 # adjusted acoustic candidate while preserving distinct occurrences elsewhere.
 rr=sorted(rr,key=lambda z:(z['word'],z['start'],z['finish']))
 out=[]
 for z in rr:
  z=dict(z);z['asc']=z['score']-dl*z['durz']
  keep=True
  for k,q in enumerate(out):
   if q['word']==z['word'] and overlap_frac(q,z)>float(os.environ.get('DEDUPOV','0.75')):
    if z['asc']>q['asc']:out[k]=z
    keep=False;break
  if keep:out.append(z)
 return sorted(out,key=lambda z:(z['start'],z['finish'],-z['asc']))
def decode(rr,dl,beta,wip,minscore,maxov,ovp):
 cc=dedup([z for z in rr if z['score']>=minscore],dl)
 n=len(cc);dp=np.full(n,-1e18);pi=np.full(n,-1,dtype=np.int32)
 for i,z in enumerate(cc):
  base=z['asc']-wip-beta*unigramcost(z['word'])
  dp[i]=base
  for j in range(i):
   p=cc[j]
   if p['start']>=z['start']:continue
   ov=max(0,min(p['finish'],z['finish'])-max(p['start'],z['start'])+1) if p['finish']>=z['start'] else 0
   if ov>maxov:continue
   # containment is a competing analysis, not a successor even when short.
   if ov>0 and ov/max(1,min(p['finish']-p['start']+1,z['finish']-z['start']+1))>0.55:continue
   val=dp[j]+z['asc']-wip-beta*paircost(p['word'],z['word'])-ovp*ov
   if RATEPEN:
    rz=float(z.get('durrate',1.0) or 1.0);rp=float(p.get('durrate',1.0) or 1.0)
    val-=RATEPEN*abs(np.log((rz+0.2)/(rp+0.2)))
   if val>dp[i]:dp[i]=val;pi[i]=j
 bi=int(np.argmax(dp)) if n else -1;path=[]
 while bi>=0:
  path.append(cc[bi]);bi=int(pi[bi])
 path.reverse();return path,(float(np.max(dp)) if n else 0.0),cc
def score_paths(dl,beta,wip,minscore,maxov,ovp):
 tp=fp=refhit=0;negrows=set();posrows=set();details={}
 for ii,rr in rows.items():
  path,best,cc=decode(rr,dl,beta,wip,minscore,maxov,ovp)
  out=[z for z in path if z['word'] in targets]
  hit=set();tp0=fp0=0
  for z in out:
   good=False
   for k,(rw,ra,rb) in enumerate(refs.get(ii,[])):
    ov=max(0,min(z['finish'],rb)-max(z['start'],ra)+1)/max(1,min(z['finish']-z['start']+1,rb-ra+1))
    if z['word']==rw and ov>=0.3:good=True;hit.add(k)
   if good:tp0+=1
   else:
    if ii>=78 and not refs.get(ii) and z['word'] in negative_true_words.get(ii,set()):
     pass
    else:
     fp0+=1
     if ii>=78 and not refs.get(ii):negrows.add(ii)
   if good:posrows.add(ii)
  tp+=tp0;fp+=fp0;refhit+=len(hit)
  details[ii]=(path,out,best,len(cc))
 return tp,fp,refhit,len(posrows),len(negrows),details
def decode_posterior(rr,dl,beta,wip,minscore,maxov,ovp):
 cc=dedup([z for z in rr if z['score']>=minscore],dl)
 n=len(cc);alpha=np.full(n,-1e18);pi=np.full(n,-1,dtype=np.int32)
 # forward max-plus lattice weights; overlap is explicitly penalized because scan
 # evidence on shared frames would otherwise be counted twice.
 for i,z in enumerate(cc):
  node=z['asc']-wip
  alpha[i]=node-beta*unigramcost(z['word'])
  for j in range(i):
   p=cc[j]
   if p['start']>=z['start']:continue
   ov=max(0,min(p['finish'],z['finish'])-max(p['start'],z['start'])+1) if p['finish']>=z['start'] else 0
   if ov>maxov:continue
   if ov>0 and ov/max(1,min(p['finish']-p['start']+1,z['finish']-z['start']+1))>0.55:continue
   val=alpha[j]+node-beta*paircost(p['word'],z['word'])-ovp*ov
   if val>alpha[i]:alpha[i]=val;pi[i]=j
 # backward best continuation excluding the current node; zero is free filler/EOS.
 bvals=np.zeros(n);succ=[[] for _ in range(n)]
 for i,p in enumerate(cc):
  for j in range(i+1,n):
   z=cc[j]
   if z['start']<=p['start']:continue
   ov=max(0,min(p['finish'],z['finish'])-max(p['start'],z['start'])+1) if p['finish']>=z['start'] else 0
   if ov>maxov:continue
   if ov>0 and ov/max(1,min(p['finish']-p['start']+1,z['finish']-z['start']+1))>0.55:continue
   succ[i].append((j,ov))
 for i in range(n-1,-1,-1):
  best=0.0
  for j,ov in succ[i]:
   z=cc[j];val=(z['asc']-wip)-beta*paircost(p['word'] if False else cc[i]['word'],z['word'])-ovp*ov+bvals[j]
   if val>best:best=val
  bvals[i]=best
 besttot=float(np.max(alpha)) if n else 0.0
 post=alpha+bvals
 for q,po in zip(cc,post):q['postmarg']=float(po-besttot)
 return cc,alpha,bvals,post,besttot


def _logaddexp_many(vals):
 vals=np.asarray(vals,dtype=np.float64)
 if not len(vals):return -np.inf
 m=float(np.max(vals))
 if not np.isfinite(m):return m
 return m+float(np.log(np.sum(np.exp(vals-m))))

def decode_logposterior(rr,dl,beta,wip,minscore,maxov,ovp):
 """Approximate exact finite-lattice posterior with log-sum-exp forward/backward.

 Scan scores are already filler-normalized acoustic gains. Unlike the max-plus
 diagnostic above, competing overlapping segmentations contribute probability
 mass here, so a strong broad competitor can suppress a shorter target even when
 neither appears on the single best path. This is still an explicit discrete
 lattice calculation, not neural inference.
 """
 cc=dedup([z for z in rr if z['score']>=minscore],dl)
 n=len(cc);alpha=np.full(n,-np.inf);bvals=np.zeros(n);trans=[[] for _ in range(n)];succ=[[] for _ in range(n)]
 for i,z in enumerate(cc):
  for j in range(i):
   p=cc[j]
   if p['start']>=z['start']:continue
   ov=max(0,min(p['finish'],z['finish'])-max(p['start'],z['start'])+1) if p['finish']>=z['start'] else 0
   if ov>maxov:continue
   if ov>0 and ov/max(1,min(p['finish']-p['start']+1,z['finish']-z['start']+1))>0.55:continue
   trans[i].append((j,ov));succ[j].append((i,ov))
 for i,z in enumerate(cc):
  node=z['asc']-wip
  vals=[node-beta*unigramcost(z['word'])]
  for j,ov in trans[i]:
   p=cc[j];vals.append(alpha[j]+node-beta*paircost(p['word'],z['word'])-ovp*ov)
  alpha[i]=_logaddexp_many(vals)
 for i in range(n-1,-1,-1):
  vals=[0.0]
  p=cc[i]
  for j,ov in succ[i]:
   z=cc[j];node=z['asc']-wip
   vals.append(node-beta*paircost(p['word'],z['word'])-ovp*ov+bvals[j])
  bvals[i]=_logaddexp_many(vals)
 finite=alpha[np.isfinite(alpha)]
 total=_logaddexp_many(finite) if len(finite) else 0.0
 for i in range(n):cc[i]['logpostmarg']=float(alpha[i]+bvals[i]-total) if np.isfinite(alpha[i]) else -np.inf
 return cc,alpha,bvals,total

def score_logposterior(dl,beta,wip,minscore,maxov,ovp,delta,amin):
 tp=fp=refhit=0;negrows=set();posrows=set();details={}
 for ii,rr in rows.items():
  cc,alpha,bv,total=decode_logposterior(rr,dl,beta,wip,minscore,maxov,ovp)
  acc=[]
  for z in cc:
   if z['word'] in targets and z['asc']>=amin and z['logpostmarg']>=-delta:
    q=dict(z);q['total']=float(total);acc.append(q)
  hit=set();tp0=fp0=0
  for z in acc:
   good=False
   for k,(rw,ra,rb) in enumerate(refs.get(ii,[])):
    ov=max(0,min(z['finish'],rb)-max(z['start'],ra)+1)/max(1,min(z['finish']-z['start']+1,rb-ra+1))
    if z['word']==rw and ov>=0.3:good=True;hit.add(k)
   if good:tp0+=1;posrows.add(ii)
   else:
    if ii>=78 and not refs.get(ii) and z['word'] in negative_true_words.get(ii,set()):
     pass
    else:
     fp0+=1
     if ii>=78 and not refs.get(ii):negrows.add(ii)
  tp+=tp0;fp+=fp0;refhit+=len(hit);details[ii]=(cc,acc,total)
 return tp,fp,refhit,len(posrows),len(negrows),details

def score_posterior(dl,beta,wip,minscore,maxov,ovp,delta,amin):
 tp=fp=refhit=0;negrows=set();posrows=set();details={}
 for ii,rr in rows.items():
  cc,alpha,bv,post,besttot=decode_posterior(rr,dl,beta,wip,minscore,maxov,ovp)
  acc=[]
  for z,a,b,po in zip(cc,alpha,bv,post):
   if z['word'] in targets and z['asc']>=amin and po+delta>=besttot:
    q=dict(z);q['post']=float(po);q['besttot']=float(besttot);acc.append(q)
  hit=set();tp0=fp0=0
  for z in acc:
   good=False
   for k,(rw,ra,rb) in enumerate(refs.get(ii,[])):
    ov=max(0,min(z['finish'],rb)-max(z['start'],ra)+1)/max(1,min(z['finish']-z['start']+1,rb-ra+1))
    if z['word']==rw and ov>=0.3:good=True;hit.add(k)
   if good:tp0+=1;posrows.add(ii)
   else:
    if ii>=78 and not refs.get(ii) and z['word'] in negative_true_words.get(ii,set()):
     pass
    else:
     fp0+=1
     if ii>=78 and not refs.get(ii):negrows.add(ii)
  tp+=tp0;fp+=fp0;refhit+=len(hit);details[ii]=(cc,acc,besttot)
 return tp,fp,refhit,len(posrows),len(negrows),details

best=[]
def mapfloat(x):
 v=float(x);return int(v) if v==int(v) else v
grid=([tuple(mapfloat(x) for x in spec.split(',')) for spec in os.environ.get('GRID','2,2,5,0,8,5').split(';')] if os.environ.get('SMOKE','0')=='1' else None)
if grid is None:
 grid=[(dl,beta,wip,minscore,maxov,ovp) for dl in [0,2,4] for beta in [0,1,2,3] for wip in [0,5,10,20] for minscore in [0,10] for maxov in [4,8] for ovp in [0,5]]
for dl,beta,wip,minscore,maxov,ovp in ([] if os.environ.get('SKIPPATHGRID','0')=='1' else grid):
      tp,fp,rh,pr,nf,det=score_paths(dl,beta,wip,minscore,maxov,ovp)
      row=(tp,fp,-nf,rh,pr,dl,beta,wip,minscore,maxov,ovp,nf)
      best.append(row)
      print('cfg dl',dl,'beta',beta,'wip',wip,'mins',minscore,'ov',maxov,'ovp',ovp,'tpfp',tp,fp,'refhit',rh,'posrows',pr,'negfa',nf,flush=True)
print('BEST tp fp -negfa refhit posrows dl beta wip mins ov ovp')
for row in sorted(best,key=lambda r:(-r[0],r[1],-r[2],-r[3],-r[4]))[:20]:print('BESTROW',row)
# save one inspectable default-ish decode
gg=grid[0];pickle.dump(score_paths(*gg)[-1],open(f'/tmp/lattice-{TAG}-jointdecode.pkl','wb'))
if os.environ.get('POSTSWEEP','0')=='1':
 out=[]
 for dl in [float(x) for x in os.environ.get('DLS','0,1,2').split(',')]:
  for beta in [float(x) for x in os.environ.get('BETAS','0,1,2').split(',')]:
   for wip in [float(x) for x in os.environ.get('WIPS','0,5,10').split(',')]:
    for maxov in [int(x) for x in os.environ.get('MAXOVS','4,8').split(',')]:
     pd=(dl,beta,wip,float(os.environ.get('MINSCORE','0')),maxov,float(os.environ.get('OVP','5')),float(os.environ.get('DELTA','10')),float(os.environ.get('AMIN','0')))
     r=score_logposterior(*pd)[:5]
     print('POSTSWEEP dl beta wip minscore maxov ovp delta amin',pd,'tp fp refhit posrows negfa',r,flush=True)
     out.append((r,pd))
 print('POSTSWEEPBEST tp fp -negfa refhit posrows params')
 for r,pd in sorted(out,key=lambda z:(-z[0][0],z[0][1],-z[0][2],-z[0][3]))[:20]:print('POSTSWEEPROW',r,pd,flush=True)
 raise SystemExit
if os.environ.get('POST','0')=='1':
 pd=tuple(mapfloat(x) for x in os.environ.get('PGRID','2,1,0,0,20,5,10,10').split(','))
 if os.environ.get('POSTMODE','log')=='max':
  print('POSTGRID-MAX',pd,score_posterior(*pd)[:5],flush=True)
  pickle.dump(score_posterior(*pd)[-1],open(f'/tmp/lattice-{TAG}-jointpost.pkl','wb'))
 else:
  print('POSTGRID-LOG',pd,score_logposterior(*pd)[:5],flush=True)
  pickle.dump(score_logposterior(*pd)[-1],open(f'/tmp/lattice-{TAG}-jointlogpost.pkl','wb'))
