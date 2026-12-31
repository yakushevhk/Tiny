# Teacher-interval oracle evaluation of targeted neighbor competition.
# Measures whether broad-vocabulary morphological/phonetic neighbors incorrectly beat true target words.
import sys,json,pickle,time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/tmp')
import anti_lexicon_lib as AL
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
from build_rule_artifacts import readwav
from build_fleurs_phone_rules import piece_groups,load_entries

def load_all():
 model=pickle.load(open('/tmp/msw100-triphone-gaussian-expanded16-adapttrain-ctx6.pkl','rb'));pmf=pickle.load(open('/tmp/fleurs-phone-backoff-filler-mix16-adapttrain.pkl','rb'))
 var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1
 arrays=(model['mu'].astype(np.float32),(1/var).astype(np.float32),np.log(var).astype(np.float32),model['weights'].astype(np.float32),pmf['mu'].astype(np.float32),(1/np.maximum(pmf['var'],1e-5)).astype(np.float32),np.log(np.maximum(pmf['var'],1e-5)).astype(np.float32),pmf['weights'].astype(np.float32))
 entries=load_entries();build=AL.sequence_builder(model,pmf);neigh=pickle.load(open('/tmp/antilexicon-neighbors-msw100.pkl','rb'))['neighbors']
 return model,pmf,arrays,entries,build,neigh

def basefor(path):
 z,ta,tb=B.uv_detail(readwav(path),'uv','cep-energy',trim_rel=0.02,trim_pad=6)
 pad=np.pad(z,((6,6),(0,0)),mode='edge')
 return np.stack([np.concatenate([pad[i+j] for j in range(13)]) for i in range(len(z))],axis=0).astype(np.float32),ta,tb

def intervals(row,trace):
 x=json.load(open(trace['prefix']+'.final.json'));ev=[z for z in x.get('forced_events',[]) if not z.get('blank')];pieces=[z.get('piece','') for z in ev];groups=piece_groups(pieces);words=trace['normalized_text'].split();segs=[];prev=0
 for e in ev:segs.append((prev,int(e['frame'])+1));prev=int(e['frame'])+1
 out=[]
 for wi,(ga,gb) in enumerate(groups):
  if wi>=len(words):break
  ea=segs[ga][0];eb=segs[gb-1][1];out.append((words[wi],ea,eb))
 return out

def strict(seq,typ,Z,a):
 return AL.strict_cost_mixed(Z,np.array(seq,dtype=np.int64),np.array(typ,dtype=np.int64),*a)

def main():
 t=time.time();model,pmf,a,entries,build,neigh=load_all();cache={}
 def seq(w):
  if w not in cache:cache[w]=build(w,entries)
  return cache[w]
 rows=[]
 for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl'):
  r=json.loads(x)
  if r['split']=='validation':rows.append(r)
 traces={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
 lex=set(neigh);results=[]
 for r in rows:
  Z,ta,tb=basefor(r['path'])
  for w,ea,eb in intervals(r,traces[r['id']]):
   if w not in lex:continue
   fa=max(0,int(round(ea*4-14-ta)));fb=min(len(Z),max(fa+2,int(round(eb*4-14-ta))));Zi=Z[fa:fb]
   if len(Zi)<5:continue
   s,ty,fbk,miss=seq(w);tc=strict(s,ty,Zi,a)
   if not np.isfinite(tc):continue
   comps=[]
   for x in neigh[w][:12]:
    ww=x['word'];ss,tt,ff,mm=seq(ww);cc=strict(ss,tt,Zi,a)
    if np.isfinite(cc):comps.append((cc,ww))
   if comps:
    bc,bw=min(comps);results.append({'id':r['id'],'word':w,'target':float(tc),'best':float(bc),'bestword':bw,'margin':float(tc-bc),'win':bc<tc,'len':len(Zi)})
 print('positive occurrences',len(results),'neighbor wins',sum(x['win'] for x in results),'rate',np.mean([x['win'] for x in results]),'median margin target-best',np.median([x['margin'] for x in results]),'sec',time.time()-t)
 vals=np.array([x['margin'] for x in results])
 for th in [-5,-2,-1,0,1,2,5]:print('target wins by >=',th,np.mean(vals>=th))
 print('worst positives')
 for x in sorted(results,key=lambda z:z['margin'])[:10]:print(x)
 pickle.dump({'results':results},open('/tmp/neighbor-oracle-positive-results.pkl','wb'))
if __name__=='__main__':main()
