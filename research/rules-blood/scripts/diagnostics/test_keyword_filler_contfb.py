# Exact finite-state keyword-versus-filler spotting control.
# Each keyword independently competes with an explicit diagonal-GMM filler state;
# no neural inference or teacher runtime is used in the scoring mechanism.
import sys,json,pickle,numpy as np,time,os
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_teacher_rules as B
from build_rule_artifacts import readwav
from multiprocessing import Pool
from numba import njit,prange
rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-alltrain-manifest.jsonl');iso_val=[x for x in rows if x['split']=='validation']
fleurs=[json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl')];cont_val=[x for x in fleurs if x['split']=='validation']
pron=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'];model=pickle.load(open('/tmp/msw100-triphone-gaussian-continuous-fallback-ctx6-mix8.pkl','rb'));names=model['names'];ni={k:i for i,k in enumerate(names)};nph=model['nphases']
def basekey(phones,u):
 p=phones[u];l='<w>' if u==0 else phones[u-1];r='</w>' if u+1==len(phones) else phones[u+1];return l+'|'+p+'|'+r
def seqfor(lab):
 phones=[p.casefold() for p in pron[lab]['phones']];out=[]
 for u,p in enumerate(phones):
  bk=basekey(phones,u)
  for q in range(nph.get(bk,1)):out.append(ni.get(bk+'#p'+str(q),0))
 return out
def basefor(x):
 z=B.uv_detail(readwav(x['path']),'uv','cep-energy',trim_rel=0.02,trim_pad=6)[0]
 pad=np.pad(z,((6,6),(0,0)),mode='edge')
 return np.stack([np.concatenate([pad[i+j] for j in range(13)]) for i in range(len(z))],axis=0).astype(np.float32)
def work(x):
 try:return basefor(x)
 except Exception:return np.zeros((0,195),dtype=np.float32)
@njit(cache=True)
def classcost(z,mu,ivar,logn,weights,k):
 best=1e30
 for q in range(mu.shape[1]):
  c=0.0
  for d in range(z.shape[0]):
   x=z[d]-mu[k,q,d];c+=x*x*ivar[k,q,d];c+=logn[k,q,d]
  c=0.5*c-weights[k,q]
  if c<best:best=c
 return best
@njit(cache=True)
def fillcost(z,mu,ivar,logn,logw):
 best=1e30
 for q in range(mu.shape[0]):
  c=0.0
  for d in range(z.shape[0]):
   x=z[d]-mu[q,d];c+=x*x*ivar[q,d];c+=logn[q,d]
  c=0.5*c-logw[q]
  if c<best:best=c
 return best
@njit(cache=True)
def scan_keyword(Z,seq,mu,ivar,logn,weights,fmu,fivar,flogn,flogw):
 T=len(Z);m=len(seq);INF=1e20
 f0=np.empty(T);f1=np.full(T,INF);P=np.full((m,T),INF)
 fc=fillcost(Z[0],fmu,fivar,flogn,flogw);f0[0]=fc
 P[0,0]=classcost(Z[0],mu,ivar,logn,weights,seq[0])
 fillsum=fc
 for t in range(1,T):
  fc=fillcost(Z[t],fmu,fivar,flogn,flogw);fillsum+=fc
  f0[t]=f0[t-1]+fc
  # Start the single keyword after any amount of filler. Zero insertion penalty here;
  # a constant penalty can be subtracted from the returned improvement exactly.
  P[0,t]=min(P[0,t-1],f0[t-1])+classcost(Z[t],mu,ivar,logn,weights,seq[0])
  lim=min(m,t+1)
  for u in range(1,lim):
   P[u,t]=min(P[u,t-1],P[u-1,t-1])+classcost(Z[t],mu,ivar,logn,weights,seq[u])
  f1[t]=min(f1[t-1],P[m-1,t-1])+fc
 best=min(P[m-1,T-1],f1[T-1])
 return fillsum-best
@njit(cache=True)
def scan_all(Z,seqflat,starts,lens,mu,ivar,logn,weights,fmu,fivar,flogn,flogw):
 out=np.empty(len(starts))
 for w in range(len(starts)):
  out[w]=scan_keyword(Z,seqflat[starts[w]:starts[w]+lens[w]],mu,ivar,logn,weights,fmu,fivar,flogn,flogw)
 return out
@njit(parallel=True,cache=True)
def scan_rows(Zs,Zl,seqflat,starts,lens,mu,ivar,logn,weights,fmu,fivar,flogn,flogw):
 out=np.empty((len(Zl),len(starts)))
 for i in prange(len(Zl)):
  out[i]=scan_all(Zs[i,:Zl[i]],seqflat,starts,lens,mu,ivar,logn,weights,fmu,fivar,flogn,flogw)
 return out
def pack(feats):
 maxl=max(len(z) for z in feats);Zs=np.zeros((len(feats),maxl,195),dtype=np.float32);Zl=np.array([len(z) for z in feats],dtype=np.int64)
 for i,z in enumerate(feats):Zs[i,:len(z)]=z
 return Zs,Zl
if __name__=='__main__':
 labs=sorted(pron);seqs=[seqfor(x) for x in labs];flat=[];starts=[];lens=[]
 for s in seqs:
  starts.append(len(flat));lens.append(len(s));flat.extend(s)
 seqflat=np.array(flat,dtype=np.int64);starts=np.array(starts,dtype=np.int64);lens=np.array(lens,dtype=np.int64)
 mu=model['mu'];var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1;ivar=1/var;logn=np.log(var);weights=model['weights'].astype(np.float32)
 # Bounded validation subsets first: all continuous OOV validation rows and a deterministic 160-row isolated subset.
 with Pool(12) as p:
  iso_feats=p.map(work,iso_val[:160],chunksize=4)
  cont_feats=p.map(work,cont_val,chunksize=4)
 Zi,Li=pack(iso_feats);Zc,Lc=pack(cont_feats)
 print('features isolated',Zi.shape,Li[:5],'continuous',Zc.shape,Lc[:5],flush=True)
 true=np.array([x['label'] for x in iso_val[:160]]);ix=np.array([labs.index(x) for x in true])
 for comp in [16]:
  fm=pickle.load(open(f'/tmp/fleurs-msw-filler-gmm{comp}.pkl','rb'));fmu=fm['means'].astype(np.float32);fvar=np.maximum(fm['variances'].astype(np.float32),1e-5);fivar=1/fvar;flogn=np.log(fvar);flogw=fm['log_weights'].astype(np.float32)
  t=time.time();Ii=scan_rows(Zi,Li,seqflat,starts,lens,mu,ivar,logn,weights,fmu,fivar,flogn,flogw);Ic=scan_rows(Zc,Lc,seqflat,starts,lens,mu,ivar,logn,weights,fmu,fivar,flogn,flogw)
  print('scan contfb comp',comp,'sec',time.time()-t,flush=True)
  np.savez(f'/tmp/msw100-keyword-filler-contfb-gmm{comp}-validation.npz',Ii=Ii,Ic=Ic,labs=np.array(labs),true=true)
  corr=np.array([Ii[i,ix[i]] for i in range(len(ix))]);bestother=np.array([np.max(np.delete(Ii[i],ix[i])) for i in range(len(ix))]);oo=Ic.max(axis=1)
  print('comp',comp,'raw improvement correct median/p10/p90',np.median(corr),np.quantile(corr,.1),np.quantile(corr,.9),'bestother med/p90',np.median(bestother),np.quantile(bestother,.9),'continuous max med/p90/max',np.median(oo),np.quantile(oo,.9),oo.max(),flush=True)
  for pen in [0,5,10,20,30,40]:
   # Constant insertion penalty subtracted from every improvement.
   c=corr-pen;o=oo-pen;bo=bestother-pen
   for thr in [0,10,20,30,40,50]:
    cov=np.mean(c>thr);fa=np.mean(o>thr);wrongfire=np.mean(bo>thr)
    if (cov>.75 and fa<.15) or thr in [0,30]:print(' comp',comp,'pen',pen,'thr',thr,'correct-cov',cov,'continuous-fa',fa,'wrongword-fire',wrongfire,flush=True)
