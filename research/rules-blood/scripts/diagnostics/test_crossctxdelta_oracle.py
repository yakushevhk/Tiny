# Upper-bound oracle neighbor competition with true cross-word phonetic contexts.
# Counterfactual neighbors are inserted at the same transcript position, so edge context comes
# from real neighboring words while interior context comes from the competitor pronunciation.
import sys,json,pickle,time
import numpy as np
sys.path.insert(0,'/tmp')
import anti_lexicon_lib as AL
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
from build_rule_artifacts import readwav
from build_fleurs_phone_rules import piece_groups,load_entries

def basefor(path):
 z,ta,tb=B.uv_detail(readwav(path),'uv','cep-energy',trim_rel=0.02,trim_pad=6)
 pad=np.pad(z,((6,6),(0,0)),mode='edge')
 return np.stack([np.concatenate([pad[i+6] if j==6 else pad[i+j]-pad[i+6] for j in range(13)]) for i in range(len(z))],axis=0).astype(np.float32),ta,tb

def load(mp,pp='/tmp/fleurs-phone-backoff-crossctxdelta20-mix16.pkl'):
 model=pickle.load(open(mp,'rb'));pmf=pickle.load(open(pp,'rb'))
 var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1;pvar=np.maximum(pmf['var'].astype(np.float32),1e-5)
 arrays=(model['mu'].astype(np.float32),(1/var).astype(np.float32),np.log(var).astype(np.float32),model['weights'].astype(np.float32),pmf['mu'].astype(np.float32),(1/pvar).astype(np.float32),np.log(pvar).astype(np.float32),pmf['weights'].astype(np.float32))
 return model,pmf,arrays

def choose(n,k):
 if k>=n:return list(range(n))
 return sorted(set(int(round(x)) for x in np.linspace(0,n-1,k)))

def make_seq(model,pmf,entries,word,left,right,T=None):
 phones=[p.casefold() for p in entries[word]];ni={k:i for i,k in enumerate(model['names'])};nph=model['nphases'];pnames=pmf['names'];pni={k:i for i,k in enumerate(pnames)}
 full=[]
 for u,p in enumerate(phones):
  l=left if u==0 else phones[u-1];r=right if u+1==len(phones) else phones[u+1];bk=l+'|'+p+'|'+r;full.append((bk,p,nph.get(bk,3)))
 total=sum(x[2] for x in full);per=99
 if T is not None and total>T:per=max(1,int(T//max(1,len(phones))))
 seq=[];typ=[];missing=0
 for bk,p,n in full:
  qs=choose(n,per);keys=[bk+'#p'+str(q) for q in qs]
  if all(k in ni for k in keys):
   for k in keys:seq.append(ni[k]);typ.append(0)
  else:
   pkeys=sorted([k for k in pnames if k.startswith(p+'#p')],key=lambda x:int(x.rsplit('#p',1)[1]));qs2=choose(len(pkeys),len(keys));sel=[pkeys[q] for q in qs2 if q<len(pkeys)]
   for k in sel[:len(keys)]:seq.append(pni[k]);typ.append(1)
   missing+=1
 return seq,typ,missing

def row_positions(row,trace):
 x=json.load(open(trace['prefix']+'.final.json'));ev=[z for z in x.get('forced_events',[]) if not z.get('blank')];pieces=[z.get('piece','') for z in ev];groups=piece_groups(pieces);words=trace['normalized_text'].split();segs=[];prev=0
 for e in ev:segs.append((prev,int(e['frame'])+1));prev=int(e['frame'])+1
 out=[]
 for wi,(ga,gb) in enumerate(groups):
  if wi<len(words) and ga<len(segs) and gb-1<len(segs):out.append((wi,words[wi],segs[ga][0],segs[gb-1][1]))
 return out

def evaluate(mp='/tmp/triphone-gaussian-crossctx22-16-adapttrain.pkl',shift=-10,pad=4):
 t0=time.time();model,pmf,a=load(mp);entries=load_entries();neigh=pickle.load(open('/tmp/antilexicon-neighbors-msw100.pkl','rb'))['neighbors']
 rows=[]
 for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl'):
  r=json.loads(x)
  if r['split']=='validation':rows.append(r)
 traces={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
 cache={};res=[]
 def seq(word,left,right,T):
  key=(word,left,right,T)
  if key not in cache:cache[key]=make_seq(model,pmf,entries,word,left,right,T)
  return cache[key]
 for row in rows:
  trace=traces[row['id']];words=trace['normalized_text'].split();wph=[[p.casefold() for p in entries[w]] if w in entries else None for w in words];Z,ta,tb=basefor(row['path'])
  for wi,w,ea,eb in row_positions(row,trace):
   if w not in neigh:continue
   fa=max(0,int(round(ea*4-14-ta))+shift-pad);fb=min(len(Z),max(fa+2,int(round(eb*4-14-ta))+shift+pad));Zi=Z[fa:fb]
   if len(Zi)<4:continue
   left=wph[wi-1][-1] if wi>0 and wph[wi-1] else '<w>';right=wph[wi+1][0] if wi+1<len(wph) and wph[wi+1] else '</w>'
   s,ty,mis=seq(w,left,right,len(Zi));tc=AL.strict_cost_mixed(Zi,np.array(s,dtype=np.int64),np.array(ty,dtype=np.int64),*a)
   if tc>=1e80:continue
   comps=[]
   for x in neigh[w][:12]:
    ss,tt,mm=seq(x['word'],left,right,len(Zi));cc=AL.strict_cost_mixed(Zi,np.array(ss,dtype=np.int64),np.array(tt,dtype=np.int64),*a)
    if cc<1e80:comps.append((cc,x['word']))
   if comps:
    bc,bw=min(comps);res.append({'margin':float(tc-bc),'target':float(tc),'best':float(bc),'word':w,'bestword':bw,'len':len(Zi),'fb':mis})
 margins=np.array([x['margin'] for x in res])
 out={'n':len(res),'targetwin':float(np.mean(margins<=0)),'median_margin':float(np.median(margins)),'sec':time.time()-t0,'results':res}
 pickle.dump(out,open('/tmp/crossctx-oracle-results.pkl','wb'))
 print(mp,'shift',shift,'pad',pad,{k:v for k,v in out.items() if k!='results'},flush=True)
 print('worst',sorted(res,key=lambda x:x['margin'],reverse=True)[:5],flush=True)
 return out
if __name__=='__main__':
 evaluate()
