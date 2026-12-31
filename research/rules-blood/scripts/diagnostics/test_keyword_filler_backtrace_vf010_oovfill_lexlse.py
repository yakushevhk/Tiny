# Keyword/filler spotting with explicit backtraced keyword duration.
# Measures duration-normalized acoustic improvement and exposes segmentation diagnostics.
exec(open('/tmp/test_keyword_filler_spotting100.py').read().split("if __name__=='__main__':")[0].replace('@njit(cache=True)','@njit').replace('@njit(parallel=True,cache=True)','@njit(parallel=True)'))
import sys,json,pickle,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
from multiprocessing import Pool
from numba import njit,prange

@njit(cache=True)
def classcost(z,mu,ivar,logn,weights,k):
 # Exact diagonal-GMM mixture NLL (logsumexp), replacing min-component approximation.
 mx=-1e300;vals=np.empty(mu.shape[1])
 for q in range(mu.shape[1]):
  c=0.0
  for d in range(z.shape[0]):
   x=z[d]-mu[k,q,d];c+=x*x*ivar[k,q,d];c+=logn[k,q,d]
  vals[q]=weights[k,q]-0.5*c
  if vals[q]>mx:mx=vals[q]
 acc=0.0
 for q in range(mu.shape[1]):acc+=np.exp(vals[q]-mx)
 return -(mx+np.log(acc))

@njit(cache=True)
def scan_keyword_bp(Z,seq,mu,ivar,logn,weights,fmu,fivar,flogn,flogw):
 T=len(Z);m=len(seq);INF=1e20
 f0=np.empty(T);f1=np.full(T,INF);P=np.full((m,T),INF)
 bp=np.zeros((m,T),dtype=np.int8);bf=np.zeros(T,dtype=np.int8)
 fc=fillcost(Z[0],fmu,fivar,flogn,flogw);f0[0]=fc
 P[0,0]=classcost(Z[0],mu,ivar,logn,weights,seq[0]);bp[0,0]=1
 fillsum=fc
 for t in range(1,T):
  fc=fillcost(Z[t],fmu,fivar,flogn,flogw);fillsum+=fc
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
def scan_all_bp(Z,seqflat,starts,lens,mu,ivar,logn,weights,fmu,fivar,flogn,flogw):
 out=np.empty((len(starts),4))
 for w in range(len(starts)):
  out[w]=scan_keyword_bp(Z,seqflat[starts[w]:starts[w]+lens[w]],mu,ivar,logn,weights,fmu,fivar,flogn,flogw)
 return out
@njit(parallel=True,cache=True)
def scan_rows_bp(Zs,Zl,seqflat,starts,lens,mu,ivar,logn,weights,fmu,fivar,flogn,flogw):
 out=np.empty((len(Zl),len(starts),4))
 for i in prange(len(Zl)):
  out[i]=scan_all_bp(Zs[i,:Zl[i]],seqflat,starts,lens,mu,ivar,logn,weights,fmu,fivar,flogn,flogw)
 return out
if __name__=='__main__':
 rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');iso_val=[x for x in rows if x['split']=='validation']
 fleurs=[json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl')];cont_val=[x for x in fleurs if x['split']=='validation']
 pron=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'];model=pickle.load(open('/tmp/msw100-triphone-gaussian-hybrid16-vf010-ctx6.pkl','rb'));names=model['names'];ni={k:i for i,k in enumerate(names)};nph=model['nphases']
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
 fm=pickle.load(open('/tmp/fleurs-oov-filler-gmm16.pkl','rb'));fmu=fm['means'].astype(np.float32);fvar=np.maximum(fm['variances'].astype(np.float32),1e-5);fivar=1/fvar;flogn=np.log(fvar);flogw=fm['log_weights'].astype(np.float32)
 t=time.time();Ii=scan_rows_bp(Zi,Li,seqflat,starts,lens,mu,ivar,logn,weights,fmu,fivar,flogn,flogw);Ic=scan_rows_bp(Zc,Lc,seqflat,starts,lens,mu,ivar,logn,weights,fmu,fivar,flogn,flogw)
 np.savez('/tmp/msw100-keyword-filler-backtrace-vf010-oovfill16-lexlse-validation.npz',Ii=Ii,Ic=Ic,labs=np.array(labs),true=np.array([x['label'] for x in iso_val[:160]]))
 print('backtrace vf010 oovfill lexlse scan sec',time.time()-t,'Ii',Ii.shape,'Ic',Ic.shape,'iso dur med',np.median(Ii[:,:,1]),'cont dur med',np.median(Ic[:,:,1]),flush=True)
