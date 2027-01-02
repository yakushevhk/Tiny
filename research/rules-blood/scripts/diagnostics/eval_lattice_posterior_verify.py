# Lattice-posterior command verification research prototype.
# A target candidate is accepted only if the best explicit finite-state word path
# improves when that candidate is present. LM is used inside the comparison, never
# as a standalone acceptance bonus.
import pickle,glob,json,re,os,collections,numpy as np,math
from numba import njit
from functools import lru_cache
TAG=os.environ.get('OUTTAG','fixstrong')
targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
lm=np.load(os.environ.get('LMFILE','/tmp/ruwiki-sparse-lm-fixed-top20000-alpha3.npz'),allow_pickle=True)
vocab=[str(x) for x in lm['vocab'].tolist()];vi={w:i for i,w in enumerate(vocab)};V=len(vocab);la=np.log(float(lm['alpha']))
EPARR=lm['edge_prev'];ENARR=lm['edge_next'];UNIARR=lm['unigram'];UPARR=lm['up'];ROWCONST=lm['rowconst']
keys=EPARR.astype(np.int64)*V+ENARR.astype(np.int64);order=np.argsort(keys,kind='stable');skeys=keys[order];scost=lm['edge_cost'][order].astype(np.float32)
unicost={str(w):float(UNIARR[i]) for i,w in enumerate(lm['vocab'])}
rawuni=pickle.load(open('/tmp/ruwiki-uni-fixed.pkl','rb'));rawbi=pickle.load(open('/tmp/ruwiki-bi-fixed.pkl','rb'));rawprev=pickle.load(open('/tmp/ruwiki-bi-prev-fixed.pkl','rb'))
rawN=sum(rawuni.values());rawV=len(rawuni)+1
def raw_uni_cost(w):return float(-math.log((rawuni.get(w,0)+1)/(rawN+rawV)))
def raw_pair_cost(a,b):return float(-math.log((rawbi.get((a,b),0)+3.0*((rawuni.get(b,0)+1)/(rawN+rawV)))/(rawprev.get(a,0)+3.0)))
def unigramcost(w):return unicost.get(w,raw_uni_cost(w))
@lru_cache(maxsize=None)
def outgoing(a):
 if a not in vi:return {}
 ia=vi[a];lo=np.searchsorted(skeys,ia*V);hi=np.searchsorted(skeys,(ia+1)*V)
 return {int(skeys[k]-ia*V):float(scost[k]) for k in range(lo,hi)}
def paircost(a,b):
 if a not in vi or b not in vi:return raw_pair_cost(a,b)
 ia,ib=vi[a],vi[b];row=outgoing(a)
 if ib in row:return row[ib]
 out=float(ROWCONST[ia]-la-np.log(UPARR[ib]))
 # Sparse rows with no observed outgoing edge are represented by -inf row
 # constants. Treating them as valid backoff creates an infinite reward in
 # cost-space decoding; fall back to raw smoothed counts instead.
 return out if np.isfinite(out) else raw_pair_cost(a,b)

def paircost_matrix_words(words):
 # Vectorized equivalent of paircost for lattice construction. The Python-loop
 # version made compact compositional lattices impractical (millions of bigram
 # lookups per row).
 ia=np.array([vi.get(w,-1) for w in words],dtype=np.int64)
 keys=ia[:,None]*V+ia[None,:]
 valid=(ia[:,None]>=0)&(ia[None,:]>=0)
 pos=np.searchsorted(skeys,keys.ravel())
 found=np.zeros(keys.size,dtype=bool);direct=np.full(keys.size,np.inf,dtype=np.float32)
 inrange=pos<len(skeys)
 ii=np.nonzero(inrange)[0]
 eq=skeys[pos[inrange]]==keys.ravel()[inrange]
 found[ii[eq]]=True;direct[ii[eq]]=scost[pos[inrange][eq]]
 out=ROWCONST[np.maximum(ia[:,None],0)]-la-np.log(UPARR[np.maximum(ia[None,:],0)])
 out=out.astype(np.float32)
 out[~valid]=np.inf
 out[found.reshape(keys.shape)]=direct[found].astype(np.float32)
 need=(~np.isfinite(out)).ravel()
 if np.any(need):
  flat=out.ravel();ww=list(words)
  for q in np.nonzero(need)[0]:flat[q]=raw_pair_cost(ww[q//len(words)],ww[q%len(words)])
  out=flat.reshape(keys.shape)
 return out
def overlap(a,b):return max(0,min(a['finish'],b['finish'])-max(a['start'],b['start'])+1)
def overlap_frac(a,b):return overlap(a,b)/max(1,min(a['finish']-a['start']+1,b['finish']-b['start']+1))
meta=pickle.load(open(os.environ.get('BEAMMETA','/tmp/beammeta-asc01lowidx.pkl'),'rb'))
cont=[json.loads(x) for x in open('/tmp/fleurs-continuous-validation.jsonl',encoding='utf-8')]
negtrue={ii:set(re.findall(r'[а-яё]+',cont[ii]['ref'].casefold())) for ii in range(len(cont))}
rows={}
for p in sorted(glob.glob(f'/tmp/lattice-{TAG}-[0-9]*.pkl')):
 m=re.search(r'-(\d+)\.pkl$',p)
 if not m:continue
 ii=int(m.group(1))
 if os.environ.get('ROWFILTER') and ii not in set(map(int,os.environ['ROWFILTER'].split(','))):continue
 rows[ii]=pickle.load(open(p,'rb'))
print('POSTERIOR rows',sorted(rows))
def acoustic(z,mode):
 if mode=='score':return z['score']
 if mode=='mean':return z.get('mean',z['score'])
 if mode=='pf10':return z['score']/max(1,z['finish']-z['start']+1)*10.0
 if mode=='pf20':return z['score']/max(1,z['finish']-z['start']+1)*20.0
 if mode=='gaprank':return z.get('mean',z['score'])-2*z.get('beamgap',0)-5*np.log1p(z.get('rank',999))-10*abs(np.log(max(z.get('durrate',1),.05)))
 if mode=='rankmix':return z.get('mean',z['score'])-5*np.log1p(z.get('rank',999))-10*abs(np.log(max(z.get('durrate',1),.05)))
 return z['score']
def dedup(rr,mode):
 out={}
 for z in sorted(rr,key=lambda z:(z['word'],z['start'],z['finish'])):
  z=dict(z);z['asc']=acoustic(z,mode)
  k=(z['word'],z['start']//8)
  if k not in out or z['asc']>out[k]['asc']:out[k]=z
 return sorted(out.values(),key=lambda z:(z['finish'],z['start']))
@njit(cache=True)
def lattice_dp(start,end,node,pair,maxov,ovp,beta,forbid):
 n=len(node);alpha=np.empty(n,np.float32);parent=np.full(n,-1,np.int32);omega=np.zeros(n,np.float32)
 for i in range(n):
  alpha[i]=node[i] if i!=forbid else -1e20
  for j in range(i):
   if j==forbid or alpha[j]<-1e10:continue
   if start[j]>=start[i]:continue
   ov=0
   if end[j]>=start[i]:
    ov=min(end[j],end[i])-max(start[j],start[i])+1
    if ov<0:ov=0
   if ov>maxov:continue
   if ov>0:
    den=min(end[j]-start[j]+1,end[i]-start[i]+1)
    if ov/max(1,den)>0.55:continue
   val=alpha[j]+node[i]-beta*pair[j,i]-ovp*ov
   if val>alpha[i]:alpha[i]=val;parent[i]=j
 for i in range(n-1,-1,-1):
  best=0.0
  if i==forbid:omega[i]=-1e20;continue
  for j in range(i+1,n):
   if j==forbid:continue
   if start[i]>=start[j]:continue
   ov=0
   if end[i]>=start[j]:
    ov=min(end[i],end[j])-max(start[i],start[j])+1
    if ov<0:ov=0
   if ov>maxov:continue
   if ov>0:
    den=min(end[i]-start[i]+1,end[j]-start[j]+1)
    if ov/max(1,den)>0.55:continue
   val=-beta*pair[i,j]-ovp*ov+node[j]+omega[j]
   if val>best:best=val
  omega[i]=best
 return alpha,parent,omega
def lattice_arrays(cc,beta,wip):
 words=sorted(set(z['word'] for z in cc));lwi={w:i for i,w in enumerate(words)}
 loc=np.array([lwi[z['word']] for z in cc],dtype=np.int32)
 pair=np.zeros((len(words),len(words)),dtype=np.float32)
 for a,ia in lwi.items():
  for b,ib in lwi.items():pair[ia,ib]=paircost(a,b)
 node=np.array([z['asc']-wip-float(os.environ.get('NODEUNI','1'))*beta*unigramcost(z['word']) for z in cc],dtype=np.float32)
 pairfull=pair[loc[:,None],loc[None,:]].copy()
 return (np.array([z['start'] for z in cc],dtype=np.int32),np.array([z['finish'] for z in cc],dtype=np.int32),node,pairfull,loc,lwi)
def lattice_scores(cc,beta,wip,maxov,ovp,forbid=None,arrays=None):
 n=len(cc)
 if not n:return -1e20,[],np.array([])
 if arrays is None:arrays=lattice_arrays(cc,beta,wip)
 start,end,node,pair,loc,lwi=arrays
 alpha,parent,om=lattice_dp(start,end,node,pair,maxov,ovp,beta,-1 if forbid is None else forbid)
 bi=int(np.argmax(alpha)) if n else -1;path=[]
 while bi>=0:
  path.append(cc[bi]);bi=int(parent[bi])
 path.reverse()
 return (float(np.max(alpha)) if n else -1e20),path,alpha+om
def evaluate(mode='mean',beta=2,wip=5,maxov=8,ovp=5,marginthr=0,minasc=-999):
 tp=fp=rh=0;pr=set();nr=set();details={}
 for ii,rr in rows.items():
  cc=dedup([z for z in rr if acoustic(z,mode)>=minasc],mode)
  arrays=lattice_arrays(cc,beta,wip)
  best,path,withscore=lattice_scores(cc,beta,wip,maxov,ovp,arrays=arrays)
  acc=[]
  for k,z in enumerate(cc):
   if z['word'] not in targets:continue
   _,_,om2=lattice_dp(arrays[0],arrays[1],arrays[2],arrays[3],maxov,ovp,beta,k)
   without=float(np.max(lattice_dp(arrays[0],arrays[1],arrays[2],arrays[3],maxov,ovp,beta,k)[0]))
   margin=float(withscore[k]-without)
   z=dict(z);z['postmargin']=margin;z['postwith']=float(withscore[k]);z['postwithout']=float(without)
   if margin>=marginthr:acc.append(z)
  # NMS after posterior acceptance
  acc2=[]
  for z in sorted(acc,key=lambda z:(-z['postmargin'],-z['asc'])):
   if any(overlap_frac(z,q)>.3 for q in acc2):continue
   acc2.append(z)
  acc=acc2;details[ii]=(acc,best,path)
  refs=meta.get(ii,{}).get('refs',[]);hit=set()
  def ovref(z,ra,rb):return max(0,min(z['finish'],rb)-max(z['start'],ra)+1)/max(1,min(z['finish']-z['start']+1,rb-ra+1))
  for k,(rw,ra,rb) in enumerate(refs):
   if any(z['word']==rw and ovref(z,ra,rb)>=.3 for z in acc):hit.add(k)
  fp0=0
  for z in acc:
   good=any(z['word']==rw and ovref(z,ra,rb)>=.3 for rw,ra,rb in refs)
   if ii>=78 and not refs and z['word'] in negtrue.get(ii,set()):good=True
   fp0+=not good
  tp+=len(hit);fp+=fp0;rh+=len(hit)
  if refs and hit:pr.add(ii)
  if ii>=78 and not refs and any(z['word'] not in negtrue.get(ii,set()) for z in acc):nr.add(ii)
 return tp,fp,rh,len(pr),len(nr),details
if __name__=='__main__':
 for mode in os.environ.get('MODES','mean,score').split(','):
  for beta in [float(x) for x in os.environ.get('BETAS','2').split(',')]:
   for wip in [float(x) for x in os.environ.get('WIPS','5').split(',')]:
    out=[]
    for mt in [float(x) for x in os.environ.get('MTHRS','-10,0,10,20').split(',')]:out.append((mt,)+evaluate(mode,beta,wip,float(os.environ.get('MAXOV','8')),float(os.environ.get('OVP','5')),mt)[:5])
    print('POST',mode,'beta',beta,'wip',wip,'marginthr tp fp refhit posrows negfa')
    for z in out:print(' ',z)
 tp,fp,rh,pr,nf,det=evaluate(os.environ.get('MODE','mean'),float(os.environ.get('BETA','2')),float(os.environ.get('WIPV','5')),float(os.environ.get('MAXOV','8')),float(os.environ.get('OVP','5')),float(os.environ.get('MTHR','0')))
 print('POSTINSPECT',(tp,fp,rh,pr,nf))
 for ii,(acc,best,path) in sorted(det.items()):
  print('POSTROW',ii,'acc',[(z['word'],z['start'],z['finish'],round(z['asc'],1),round(z['postmargin'],1)) for z in acc])
  print('POSTPATH',ii,[(z['word'],z['start'],z['finish'],round(z['asc'],1)) for z in path])
