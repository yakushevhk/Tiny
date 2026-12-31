# Rescore strongest filler candidates with explicit phonetic-neighbor competition.
# Offline diagnostic: asks whether correct broad-vocabulary alternatives explain false keyword fires.
import sys,json,pickle,time
import numpy as np
from numba import njit
sys.path.insert(0,'/tmp')
import anti_lexicon_lib as AL
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
from build_rule_artifacts import readwav
sys.path.insert(0,'/tmp')
from analyze_spotting_positions22 import intervals_for

def basefor(path):
 z,ta,tb=B.uv_detail(readwav(path),'uv','cep-energy',trim_rel=0.02,trim_pad=6)
 pad=np.pad(z,((6,6),(0,0)),mode='edge')
 return np.stack([np.concatenate([pad[i+j] for j in range(13)]) for i in range(len(z))],axis=0).astype(np.float32),ta,tb

def load_all():
 model=pickle.load(open('/tmp/triphone-gaussian-hiddenflux22-16-adapttrain.pkl','rb'));pmf=pickle.load(open('/tmp/fleurs-phone-backoff-crossctx22-mix16.pkl','rb'))
 var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1;pvar=np.maximum(pmf['var'].astype(np.float32),1e-5)
 arrays=(model['mu'].astype(np.float32),(1/var).astype(np.float32),np.log(var).astype(np.float32),model['weights'].astype(np.float32),pmf['mu'].astype(np.float32),(1/pvar).astype(np.float32),np.log(pvar).astype(np.float32),pmf['weights'].astype(np.float32))
 return model,pmf,arrays

def choose(n,k):
 if k>=n:return list(range(n))
 return sorted(set(int(round(x)) for x in np.linspace(0,n-1,k)))

def make_seq(model,pmf,entries,w):
 phones=[p.casefold() for p in entries[w]];ni={k:i for i,k in enumerate(model['names'])};nph=model['nphases'];pnames=pmf['names'];pni={k:i for i,k in enumerate(pnames)};seq=[];typ=[]
 for u,p in enumerate(phones):
  bk=('<w>' if u==0 else phones[u-1])+'|'+p+'|'+('</w>' if u+1==len(phones) else phones[u+1]);keys=[bk+'#p'+str(q) for q in range(nph.get(bk,3))]
  if all(k in ni for k in keys):
   seq.extend(ni[k] for k in keys);typ.extend([0]*len(keys))
  else:
   pkeys=sorted([k for k in pnames if k.startswith(p+'#p')],key=lambda x:int(x.rsplit('#p',1)[1]));sel=pkeys[:len(keys)]
   seq.extend(pni[k] for k in sel);typ.extend([1]*len(sel))
 return seq,typ

def cost(Z,seq,typ,a):
 return AL.strict_cost_mixed(Z,np.array(seq,dtype=np.int64),np.array(typ,dtype=np.int64),*a)

def candidates(fn,negative=False):
 z=np.load(fn,allow_pickle=True);Ic=z['Ic'];labs=[str(x) for x in z['labs']];out=[]
 if negative:
  rows=[json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-upstream-rejectval-negative-manifest.jsonl')]
  for i,r in enumerate(rows):
   pf=Ic[i,:,0]/np.maximum(Ic[i,:,1],1);j=int(np.argmax(pf));out.append({'row':i,'id':r['id'],'path':r['path'],'word':labs[j],'pf':float(pf[j]),'cnt':float(Ic[i,j,1]),'first':int(Ic[i,j,2]),'last':int(Ic[i,j,3]),'hit':False})
 else:
  rows=[]
  for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl'):
   r=json.loads(x)
   if r['split']=='validation':rows.append(r)
  traces={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
  for i,r in enumerate(rows):
   inter=intervals_for(r,traces[r['id']]);pf=Ic[i,:,0]/np.maximum(Ic[i,:,1],1);j=int(np.argmax(pf));w=labs[j];first=int(Ic[i,j,2]);last=int(Ic[i,j,3])
   if last<first:last=first+int(max(Ic[i,j,1]-1,0))
   ov=0
   for a,b in inter.get(w,[]):
    il=max(0,min(last,b)-max(first,a)+1);ov=max(ov,il/max(1,min(b-a+1,last-first+1)))
   out.append({'row':i,'id':r['id'],'path':r['path'],'word':w,'pf':float(pf[j]),'cnt':float(Ic[i,j,1]),'first':first,'last':last,'hit':bool(inter.get(w)) and ov>=.25})
 return out

def main(posfn='/tmp/msw100-keyword-filler-backtrace-hiddenflux22-phonefill-validation.npz',negfn='/tmp/msw100-keyword-filler-backtrace-hiddenflux22-rejectvalneg.npz'):
 t0=time.time();model,pmf,a=load_all();entries=AL.load_entries() if hasattr(AL,'load_entries') else None
 if entries is None:
  sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
  from build_fleurs_phone_rules import load_entries
  entries=load_entries()
 neigh=pickle.load(open('/tmp/antilexicon-neighbors-msw100.pkl','rb'))['neighbors'];cache={}
 def seq(w):
  if w not in cache:cache[w]=make_seq(model,pmf,entries,w)
  return cache[w]
 results=[]
 for negative,fn in [(False,posfn),(True,negfn)]:
  for c in candidates(fn,negative):
   Z,ta,tb=basefor(c['path']);fa=max(0,c['first']);fb=min(len(Z),max(fa+2,c['last']+1));Zi=Z[fa:fb]
   if len(Zi)<4:continue
   w=c['word'];s,t=seq(w);tc=cost(Zi,s,t,a);comps=[]
   for x in neigh.get(w,[])[:12]:
    if x['word'] not in entries:continue
    ss,tt=seq(x['word']);cc=cost(Zi,ss,tt,a)
    if cc<1e80:comps.append((cc,x['word']))
   bc,bw=min(comps) if comps else (1e80,'')
   c.update({'targetcost':float(tc),'bestcost':float(bc),'bestword':bw,'margin':float(tc-bc),'negative':negative,'len':len(Zi)});results.append(c)
   if len(results)%30==0:print('done',len(results),'sec',time.time()-t0,flush=True)
 pickle.dump(results,open('/tmp/neighbor-rescore-scan-results.pkl','wb'))
 for negative in [False,True]:
  rr=[x for x in results if x['negative']==negative]
  print('NEG' if negative else 'POS','n',len(rr),'targetwin',np.mean([x['margin']<=0 for x in rr]),'margin med',np.median([x['margin'] for x in rr]))
  for th in [0,2,4,6]:
   base=[x for x in rr if x['pf']>th];keep=[x for x in base if x['margin']<=0]
   print(' th',th,'base',len(base),'targetwins kept',len(keep),'rejected',len(base)-len(keep))
 print('pos hit breakdown')
 for th in [0,2,4,6]:
  rr=[x for x in results if not x['negative'] and x['pf']>th]
  print(' th',th,'hitbase',sum(x['hit'] for x in rr),'hit kept',sum(x['hit'] and x['margin']<=0 for x in rr),'falsebase',sum(not x['hit'] for x in rr),'false kept',sum((not x['hit']) and x['margin']<=0 for x in rr))
 print('sec',time.time()-t0)
if __name__=='__main__':main()
