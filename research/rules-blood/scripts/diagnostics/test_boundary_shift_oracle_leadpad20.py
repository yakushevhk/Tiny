# Compare all-phase versus duration-adaptive compressed triphone sequences on true continuous target intervals.
import sys,json,pickle,time
import numpy as np
sys.path.insert(0,'/tmp')
import anti_lexicon_lib as AL
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from build_fleurs_phone_rules import load_entries
import build_teacher_rules as B
from build_rule_artifacts import readwav
from msc_features import frames_from_pcm,cmvn,CEP,speech_segment
from test_neighbor_oracle_competition import intervals

def uv_detail_leadpad(x,lead=20,trail=6):
 raw=frames_from_pcm(x);tr,a0,b0=speech_segment(raw,rel=0.02,pad=0)
 a=max(0,a0-lead);b=min(len(raw),b0+trail);tr=raw[a:b]
 z=cmvn(tr)[:,:CEP];sd=z.std(axis=0)+1e-6;base=z/sd
 w=np.array([1.0]*5+[0.55]*8);cep=base[:,:13]*w
 e=tr[:,CEP].astype(float);zc=tr[:,CEP+1].astype(float)
 e=(e-e.mean())/(e.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
 return np.concatenate([cep,(0.5*e)[:,None],(0.5*zc)[:,None]],axis=1),a,b

def basefor(path):
 z,ta,tb=uv_detail_leadpad(readwav(path));pad=np.pad(z,((6,6),(0,0)),mode='edge')
 return np.stack([np.concatenate([pad[i+j] for j in range(13)]) for i in range(len(z))],axis=0).astype(np.float32),ta,tb


def load_model(path):
 model=pickle.load(open(path,'rb'));pmf=pickle.load(open('/tmp/fleurs-phone-backoff-filler-mix16-adapttrain.pkl','rb'))
 var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1
 arrays=(model['mu'].astype(np.float32),(1/var).astype(np.float32),np.log(var).astype(np.float32),model['weights'].astype(np.float32),pmf['mu'].astype(np.float32),(1/np.maximum(pmf['var'],1e-5)).astype(np.float32),np.log(np.maximum(pmf['var'],1e-5)).astype(np.float32),pmf['weights'].astype(np.float32))
 return model,pmf,arrays

def make_builder(model,pmf,entries,mode):
 names=set(model['names']);ni={k:i for i,k in enumerate(model['names'])};nph=model['nphases'];pnames=pmf['names'];pni={k:i for i,k in enumerate(pnames)}
 def choose(n,k):
  if k>=n:return list(range(n))
  return sorted(set(int(round(x)) for x in np.linspace(0,n-1,k)))
 def build(w,T=None):
  phones=[p.casefold() for p in entries[w]];seq=[];typ=[];fb=0
  # Adaptive compression only when strict all-phase minimum duration cannot fit.
  fulln=sum(nph.get(('<w>' if u==0 else phones[u-1])+'|'+p+'|'+('</w>' if u+1==len(phones) else phones[u+1]),3) for u,p in enumerate(phones))
  if mode=='mid':per=1
  elif mode=='adaptive' and T is not None and fulln>T:per=max(1,int(T//max(1,len(phones))))
  else:per=99
  for u,p in enumerate(phones):
   bk=('<w>' if u==0 else phones[u-1])+'|'+p+'|'+('</w>' if u+1==len(phones) else phones[u+1]);n=nph.get(bk,3);qs=choose(n,per);keys=[bk+'#p'+str(q) for q in qs]
   if all(k in ni for k in keys):
    seq.extend(ni[k] for k in keys);typ.extend([0]*len(keys))
   else:
    pkeys=sorted([k for k in pnames if k.startswith(p+'#p')],key=lambda x:int(x.rsplit('#p',1)[1]));pn=len(pkeys);qs2=choose(pn,per);pkeys=[pkeys[q] for q in qs2 if q<pn]
    if not pkeys:continue
    seq.extend(pni[k] for k in pkeys);typ.extend([1]*len(pkeys));fb+=1
  return seq,typ,fb
 return build

def evaluate(modelpath,mode,padframes=0,shiftframes=0):
 model,pmf,a=load_model(modelpath);entries=load_entries();build0=make_builder(model,pmf,entries,mode);neigh=pickle.load(open('/tmp/antilexicon-neighbors-msw100.pkl','rb'))['neighbors']
 rows=[]
 for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl'):
  r=json.loads(x)
  if r['split']=='validation':rows.append(r)
 traces={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
 cache={}
 def seq(w,T):
  key=(w,T if mode=='adaptive' else 0)
  if key not in cache:cache[key]=build0(w,T)
  return cache[key]
 res=[]
 for r in rows:
  Z,ta,tb=basefor(r['path'])
  for w,ea,eb in intervals(r,traces[r['id']]):
   if w not in neigh:continue
   fa=max(0,int(round(ea*4-14-ta))+shiftframes-padframes);fb=min(len(Z),max(fa+2,int(round(eb*4-14-ta))+shiftframes+padframes));Zi=Z[fa:fb]
   if len(Zi)<4:continue
   s,t,f=seq(w,len(Zi));tc=AL.strict_cost_mixed(Zi,np.array(s,dtype=np.int64),np.array(t,dtype=np.int64),*a)
   if tc>=1e80:continue
   comps=[]
   for x in neigh[w][:12]:
    ss,tt,ff=seq(x['word'],len(Zi));cc=AL.strict_cost_mixed(Zi,np.array(ss,dtype=np.int64),np.array(tt,dtype=np.int64),*a)
    if cc<1e80:comps.append((cc,x['word']))
   if comps:
    bc,bw=min(comps);res.append((tc-bc,tc,bc,w,bw,len(Zi),len(s)))
 margins=np.array([x[0] for x in res])
 return {'n':len(res),'targetwin':float(np.mean(margins<=0)),'median_margin':float(np.median(margins)),'infdrop':160-len(res),'examples':sorted(res,key=lambda x:x[0],reverse=True)[:5]}
if __name__=='__main__':
 for mp in ['/tmp/msw100-triphone-gaussian-expanded16-adapttrain-ctx6.pkl','/tmp/triphone-gaussian-acoustic-aligned16-r1.pkl']:
  for shift in [-8,-4,0,4,8]:
   for pad in [0,4]:
    r=evaluate(mp,'all',pad,shift);print(mp.split('/')[-1],'shift',shift,'pad',pad,{k:v for k,v in r.items() if k!='examples'},flush=True)
