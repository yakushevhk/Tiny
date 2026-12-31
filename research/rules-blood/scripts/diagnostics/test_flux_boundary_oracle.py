# Compare all-phase versus duration-adaptive compressed triphone sequences on true continuous target intervals.
import sys,json,pickle,time
import numpy as np
sys.path.insert(0,'/tmp')
import anti_lexicon_lib as AL
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from build_fleurs_phone_rules import load_entries
from test_neighbor_oracle_competition import basefor,intervals

def load_model(path):
 model=pickle.load(open(path,'rb'));pmf=pickle.load(open('/tmp/fleurs-phone-backoff-crossctx22-mix16.pkl','rb'))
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

def endpoint_refine(e,ta,Z,hf,sf,use_hidden=True,use_spectral=True):
 nom=int(round(e*4-22-ta));est=nom
 if use_hidden and len(hf)>2:
  ue=(nom+ta+22)/4.0;lo=max(1,int(np.floor(ue))-3);hi=min(len(hf)-1,int(np.ceil(ue))+3)
  if hi>=lo:
   be=int(lo+np.argmax(hf[lo:hi+1]));est=int(round(be*4-22-ta));est=max(nom-10,min(nom+10,est))
 if use_spectral and len(sf)>2:
  lo=max(1,est-3);hi=min(len(sf)-1,est+3)
  if hi>=lo:est=int(lo+np.argmax(sf[lo:hi+1]))
 return max(0,min(len(Z)-1,est))

def evaluate_flux(modelpath,use_hidden=True,use_spectral=True,padframes=0):
 model,pmf,a=load_model(modelpath);entries=load_entries();build0=make_builder(model,pmf,entries,'all');neigh=pickle.load(open('/tmp/antilexicon-neighbors-msw100.pkl','rb'))['neighbors']
 rows=[]
 for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl'):
  r=json.loads(x)
  if r['split']=='validation':rows.append(r)
 traces={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces-exact-activations88/beam1/validation/index.jsonl')}
 cache={}
 def seq(w,T):
  key=(w,T)
  if key not in cache:cache[key]=build0(w,T)
  return cache[key]
 res=[];skipped=0
 for r in rows:
  if r['id'] not in traces:skipped+=1;continue
  tr=traces[r['id']];Z,ta,tb=basefor(r['path']);base=Z[:,90:105] if Z.shape[1]>=195 else Z
  d=base[2:]-base[:-2];sf=np.sqrt((d*d).sum(axis=1));sf=np.pad(sf,(1,1),mode='edge')
  hp=tr['prefix']+'-encoder_output.f32bin';H=np.fromfile(hp,dtype='<f4').reshape(int(tr['encoder_frames']),512);hf=np.sqrt(((H[1:]-H[:-1])**2).sum(axis=1));hf=np.pad(hf,(1,1),mode='edge')
  for w,ea,eb in intervals(r,tr):
   if w not in neigh:continue
   fa=max(0,endpoint_refine(ea,ta,Z,hf,sf,use_hidden,use_spectral)-padframes);fb=min(len(Z),endpoint_refine(eb,ta,Z,hf,sf,use_hidden,use_spectral)+padframes)
   if fb-fa<4:continue
   Zi=Z[fa:fb];s,t,f=seq(w,len(Zi));tc=AL.strict_cost_mixed(Zi,np.array(s,dtype=np.int64),np.array(t,dtype=np.int64),*a)
   if tc>=1e80:continue
   comps=[]
   for x in neigh[w][:12]:
    ss,tt,ff=seq(x['word'],len(Zi));cc=AL.strict_cost_mixed(Zi,np.array(ss,dtype=np.int64),np.array(tt,dtype=np.int64),*a)
    if cc<1e80:comps.append((cc,x['word']))
   if comps:
    bc,bw=min(comps);res.append((tc-bc,tc,bc,w,bw,len(Zi),len(s)))
 margins=np.array([x[0] for x in res]) if res else np.array([])
 return {'n':len(res),'targetwin':float(np.mean(margins<=0)) if len(res) else 0.0,'median_margin':float(np.median(margins)) if len(res) else 0.0,'skipped_rows':skipped,'examples':sorted(res,key=lambda x:x[0],reverse=True)[:5]}
