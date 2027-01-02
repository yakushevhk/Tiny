# Keyword/filler spotting with explicit backtraced keyword duration.
# Measures duration-normalized acoustic improvement and exposes segmentation diagnostics.
exec(open('/tmp/test_keyword_filler_spotting100.py').read().split("if __name__=='__main__':")[0].replace('@njit(cache=True)','@njit').replace('@njit(parallel=True,cache=True)','@njit(parallel=True)'))
import sys,json,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
from multiprocessing import Pool
from numba import njit,prange
@njit(cache=True)
def scan_keyword_bp(Z,seq,mu,ivar,logn,weights,fcs):
 T=len(Z);m=len(seq);INF=1e20
 f0=np.empty(T);f1=np.full(T,INF);P=np.full((m,T),INF)
 bp=np.zeros((m,T),dtype=np.int8);bf=np.zeros(T,dtype=np.int8)
 fc=fcs[0];f0[0]=fc
 P[0,0]=classcost(Z[0],mu,ivar,logn,weights,seq[0]);bp[0,0]=1
 fillsum=fc
 for t in range(1,T):
  fc=fcs[t];fillsum+=fc
  f0[t]=f0[t-1]+fc
  ec=classcost(Z[t],mu,ivar,logn,weights,seq[0])
  if P[0,t-1]<=f0[t-1]:P[0,t]=P[0,t-1]+ec;bp[0,t]=0
  else:P[0,t]=f0[t-1]+ec;bp[0,t]=1
  lim=min(m,t+1)
  for u in range(1,lim):
   ec=classcost(Z[t],mu,ivar,logn,weights,seq[u])
   if P[u,t-1]<=P[u-1,t-1]:P[u,t]=P[u,t-1]+ec;bp[u,t]=0
   else:P[u,t]=P[u-1,t-1]+ec;bp[u,t]=1
  if f1[t-1]<=P[m-1,t-1]:f1[t]=f1[t-1]+fc;bf[t]=0
  else:f1[t]=P[m-1,t-1]+fc;bf[t]=1
 endscore=P[m-1,T-1]
 if endscore<=f1[T-1]:best=endscore;state=0
 else:best=f1[T-1];state=1
 # Backtrace only the extent occupied by word states. Frame count is explicit duration evidence.
 t=T-1;u=m-1;count=0;first=-1;last=-1
 if state==0:
  last=t
 else:
  last=-1
 while t>=0:
  if state==1:
   if bf[t]==0:
    t-=1
    if t<0:break
    continue
   state=0;u=m-1;t-=1
   if t>=0:last=t
   continue
  if t<0:break
  if first<0 and last<0:last=t
  count+=1;first=t
  b=bp[u,t]
  if u==0 and b==1:break
  if b==0:
   t-=1
  else:
   u-=1;t-=1
  if u<0:break
 if count<=0:count=1
 return np.array([fillsum-best,float(count),float(first),float(last)])

@njit(cache=True)
def lecost(z,mu,ivar,logn,logw):
 best=1e100
 for q in range(mu.shape[0]):
  c=0.0
  for d in range(mu.shape[1]):
   x=z[d];diff=x-mu[q,d];c+=diff*diff*ivar[q,d]+logn[q,d]
  total=0.5*c-logw[q]
  if total<best:best=total
 return best
@njit(cache=True)
def anti_phone_costs(Z,pseq,pprev,pfirst,pfirsts,pfinals,pmu,pivar,plogn,pw,lmu,livar,llogn,lw):
 # Viterbi phone-loop anti-model. The emitted cost is the acoustic cost of the
 # best sequential phone state at each frame, optionally improved by explicit low-energy pause states.
 T=len(Z);S=len(pseq);INF=1e90
 dp=np.empty((T,S),dtype=np.float32);bp=np.empty((T,S),dtype=np.int32)
 z=Z[0]
 for si in range(S):
  if pfirst[si]:dp[0,si]=classcost(z,pmu,pivar,plogn,pw,pseq[si])
  else:dp[0,si]=INF
  bp[0,si]=-1
 for t in range(1,T):
  z=Z[t]
  bestend=INF;bestpred=0
  for fi in range(len(pfinals)):
   ps=pfinals[fi]
   if dp[t-1,ps]<bestend:bestend=dp[t-1,ps];bestpred=ps
  for si in range(S):
   ec=classcost(z,pmu,pivar,plogn,pw,pseq[si])
   best=dp[t-1,si];pred=si
   if pfirst[si]:
    if bestend<best:best=bestend;pred=bestpred
   else:
    ps=pprev[si];alt=dp[t-1,ps]
    if alt<best:best=alt;pred=ps
   dp[t,si]=ec+best;bp[t,si]=pred
 end=0
 for si in range(1,S):
  if dp[T-1,si]<dp[T-1,end]:end=si
 path=np.empty(T,dtype=np.int64);s=end
 for t in range(T-1,-1,-1):
  path[t]=s;s=bp[t,s]
  if s<0:s=0
 out=np.empty(T,dtype=np.float32)
 for t in range(T):
  pc=classcost(Z[t],pmu,pivar,plogn,pw,pseq[path[t]])
  lc=lecost(Z[t],lmu,livar,llogn,lw)
  out[t]=pc
  if lc<pc:out[t]=lc
 return out

@njit(cache=True)
def scan_all_bp(Z,seqflat,starts,lens,mu,ivar,logn,weights,pseq,pprev,pfirst,pfirsts,pfinals,pmu,pivar,plogn,pw,lmu,livar,llogn,lw):
 fcs=anti_phone_costs(Z,pseq,pprev,pfirst,pfirsts,pfinals,pmu,pivar,plogn,pw,lmu,livar,llogn,lw)
 out=np.empty((len(starts),4))
 for w in range(len(starts)):
  out[w]=scan_keyword_bp(Z,seqflat[starts[w]:starts[w]+lens[w]],mu,ivar,logn,weights,fcs)
 return out
@njit(parallel=True,cache=True)
def scan_rows_bp(Zs,Zl,seqflat,starts,lens,mu,ivar,logn,weights,pseq,pprev,pfirst,pfirsts,pfinals,pmu,pivar,plogn,pw,lmu,livar,llogn,lw):
 out=np.empty((len(Zl),len(starts),4))
 for i in prange(len(Zl)):
  out[i]=scan_all_bp(Zs[i,:Zl[i]],seqflat,starts,lens,mu,ivar,logn,weights,pseq,pprev,pfirst,pfirsts,pfinals,pmu,pivar,plogn,pw,lmu,livar,llogn,lw)
 return out
if __name__=='__main__':
 rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');iso_val=[x for x in rows if x['split']=='validation']
 fleurs=[json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl')];cont_val=[x for x in fleurs if x['split']=='validation']
 pron=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'];model=pickle.load(open('/tmp/msw100-triphone-gaussian-hybrid16-upstream-vf003-ctx6.pkl','rb'));names=model['names'];ni={k:i for i,k in enumerate(names)};nph=model['nphases']
 def basekey(phones,u):
  p=phones[u];l='<w>' if u==0 else phones[u-1];r='</w>' if u+1==len(phones) else phones[u+1];return l+'|'+p+'|'+r
 def seqfor(lab):
  phones=[p.casefold() for p in pron[lab]['phones']];out=[]
  for u,p in enumerate(phones):
   bk=basekey(phones,u)
   for q in range(nph.get(bk,1)):out.append(ni.get(bk+'#p'+str(q),0))
  return out
 labs=sorted(pron);seqs=[seqfor(x) for x in labs];flat=[];starts=[];lens=[]
 for s in seqs:starts.append(len(flat));lens.append(len(s));flat.extend(s)
 seqflat=np.array(flat,dtype=np.int64);starts=np.array(starts,dtype=np.int64);lens=np.array(lens,dtype=np.int64)
 with Pool(10) as p:
  iso_feats=p.map(work,iso_val[:160],chunksize=4);cont_feats=p.map(work,cont_val,chunksize=4)
 Zi,Li=pack(iso_feats);Zc,Lc=pack(cont_feats)
 mu=model['mu'];var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1;ivar=1/var;logn=np.log(var);weights=model['weights'].astype(np.float32)
 pmf=pickle.load(open('/tmp/fleurs-phone-backoff-filler-mix8.pkl','rb'));pnames=pmf['names'];phones=pmf['phones'];pnph=pmf['nphases'];pseq=[];pprev=[];pfirst=[];pfirsts=[];pfinals=[]
 for p in phones:
  qs=sorted(int(x.split('#p')[1]) for x in pnames if x.startswith(p+'#p'));baseix=len(pseq)
  for qi,q in enumerate(qs):pseq.append(pnames.index(p+'#p'+str(q)));pprev.append(baseix+qi-1 if qi else -1);pfirst.append(qi==0)
  pfirsts.append(baseix);pfinals.append(baseix+len(qs)-1)
 pseq=np.array(pseq,dtype=np.int64);pprev=np.array(pprev,dtype=np.int64);pfirst=np.array(pfirst,dtype=np.bool_);pfirsts=np.array(pfirsts,dtype=np.int64);pfinals=np.array(pfinals,dtype=np.int64)
 pmu=pmf['mu'].astype(np.float32);pvar=np.maximum(pmf['var'].astype(np.float32),1e-5);pivar=1/pvar;plogn=np.log(pvar);pw=pmf['weights'].astype(np.float32)
 le=pickle.load(open('/tmp/fleurs-lowenergy-filler-kmeans8.pkl','rb'));lmu=le['means'].astype(np.float32);lvar=np.maximum(le['variances'].astype(np.float32),1e-5);livar=1/lvar;llogn=np.log(lvar);lw=(le['log_weights']+np.log(0.35)).astype(np.float32)
 t=time.time();Ii=scan_rows_bp(Zi,Li,seqflat,starts,lens,mu,ivar,logn,weights,pseq,pprev,pfirst,pfirsts,pfinals,pmu,pivar,plogn,pw,lmu,livar,llogn,lw);Ic=scan_rows_bp(Zc,Lc,seqflat,starts,lens,mu,ivar,logn,weights,pseq,pprev,pfirst,pfirsts,pfinals,pmu,pivar,plogn,pw,lmu,livar,llogn,lw)
 np.savez('/tmp/msw100-keyword-filler-backtrace-upvf003-seqphonefill-validation.npz',Ii=Ii,Ic=Ic,labs=np.array(labs),true=np.array([x['label'] for x in iso_val[:160]]))
 print('backtrace upvf003 seqphonefill scan sec',time.time()-t,'Ii',Ii.shape,'Ic',Ic.shape,'iso dur med',np.median(Ii[:,:,1]),'cont dur med',np.median(Ic[:,:,1]),flush=True)
