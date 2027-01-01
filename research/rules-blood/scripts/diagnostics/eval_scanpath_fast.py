# Fast best-path membership evaluation with per-row lattice-array caching.
import os,sys,pickle,numpy as np
sys.path.insert(0,'/tmp')
os.environ.setdefault('OUTTAG','fullspandur')
import eval_lattice_posterior_verify as ep
DMIN=pickle.load(open('/tmp/duration-min-cache.pkl','rb'))

def ovref(z,ra,rb):return max(0,min(z['finish'],rb)-max(z['start'],ra)+1)/max(1,min(z['finish']-z['start']+1,rb-ra+1))
def build(ii,mode,aw):
 rr=ep.rows[ii]
 if mode=='s0':
  rr=[dict(z,score=z['score']-DMIN.get(z['word'],0.0),mean=z.get('mean',z['score'])-DMIN.get(z['word'],0.0)) for z in rr]
  cc=ep.dedup(rr,'mean')
 else:cc=ep.dedup(rr,mode)
 if aw!=1.0:cc=[dict(z,asc=z['asc']*aw) for z in cc]
 # Prune negative-gain long words for tractability. This is not mathematically
 # exact for short function words: inserting a weak acoustic word can lower the
 # sum of two bigram costs (for example `заболевания в этом`). Retain targets and
 # orthographically short words even when their independent scan gain is negative.
 if os.environ.get('PRUNEZERO','1')=='1':cc=[z for z in cc if z['asc']>=0.0 or z['word'] in ep.targets or len(z['word'])<=3]
 if not cc:return None
 words=sorted(set(z['word'] for z in cc));lwi={w:i for i,w in enumerate(words)}
 loc=np.array([lwi[z['word']] for z in cc],dtype=np.int32)
 pair=ep.paircost_matrix_words(words).astype(np.float32)
 pairfull=pair[loc[:,None],loc[None,:]].copy()
 uni=np.array([ep.unigramcost(z['word']) for z in cc],dtype=np.float32)
 asc=np.array([z['asc'] for z in cc],dtype=np.float32)
 start=np.array([z['start'] for z in cc],dtype=np.int32);end=np.array([z['finish'] for z in cc],dtype=np.int32)
 return cc,start,end,asc,uni,pairfull

def decode(arr,beta,wip,maxov=8,ovp=5):
 cc,start,end,asc,uni,pairfull=arr
 node=asc-wip-float(os.environ.get('NODEUNI','1'))*beta*uni
 alpha,parent,om=ep.lattice_dp(start,end,node.astype(np.float32),pairfull,maxov,ovp,beta,-1)
 bi=int(np.argmax(alpha));path=[]
 while bi>=0:
  path.append(cc[bi]);bi=int(parent[bi])
 path.reverse();return path,float(np.max(alpha))

def evalall(mode='mean',aw=1,betas=(0,.5,1,2),wips=(0,2,5),maxov=8,ovp=5):
 cache={ii:build(ii,mode,aw) for ii in ep.rows}
 out=[]
 for beta in betas:
  for wip in wips:
   tp=fp=rh=0;pr=set();nr=set();det={}
   for ii,arr in cache.items():
    if arr is None:continue
    path,best=decode(arr,beta,wip,maxov,ovp)
    acc=[z for z in path if z['word'] in ep.targets];det[ii]=(acc,path)
    refs=ep.meta.get(ii,{}).get('refs',[]);hit=set()
    for k,(rw,ra,rb) in enumerate(refs):
     if any(z['word']==rw and ovref(z,ra,rb)>=.3 for z in acc):hit.add(k)
    fp0=0
    for z in acc:
     good=any(z['word']==rw and ovref(z,ra,rb)>=.3 for rw,ra,rb in refs)
     if ii>=78 and not refs and z['word'] in ep.negtrue.get(ii,set()):good=True
     fp0+=not good
    tp+=len(hit);fp+=fp0;rh+=len(hit)
    if refs and hit:pr.add(ii)
    if ii>=78 and not refs and any(z['word'] not in ep.negtrue.get(ii,set()) for z in acc):nr.add(ii)
   out.append((beta,wip,(tp,fp,rh,len(pr),len(nr)),det))
 return out
if __name__=='__main__':
 betas=[float(x) for x in os.environ.get('BETAS','0,0.5,1,2').split(',')]
 wips=[float(x) for x in os.environ.get('WIPS','0,2,5').split(',')]
 for mode in os.environ.get('MODES','mean').split(','):
  for aw in [float(x) for x in os.environ.get('AWS','1').split(',')]:
   res=evalall(mode,aw,betas,wips,float(os.environ.get('MAXOV','8')),float(os.environ.get('OVP','5')))
   for beta,wip,m,det in res:print('PATH',mode,'aw',aw,'beta',beta,'wip',wip,m,flush=True)
