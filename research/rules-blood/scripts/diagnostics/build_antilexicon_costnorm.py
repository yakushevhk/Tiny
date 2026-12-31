# Estimate word-specific strict-alignment cost normalization on true teacher-aligned occurrences.
# This converts raw continuous-density scores into comparable explicit deviations.
import sys,json,pickle,collections,time,os
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/tmp')
import anti_lexicon_lib as AL
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_teacher_rules as B
from build_rule_artifacts import readwav
from build_fleurs_phone_rules import piece_groups,load_entries

MINFREQ=5
G={}
def setup():
 model=pickle.load(open('/tmp/msw100-triphone-gaussian-expanded16-adapttrain-ctx6.pkl','rb'));pmf=pickle.load(open('/tmp/fleurs-phone-backoff-filler-mix16-adapttrain.pkl','rb'))
 var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1;ivar=(1/var).astype(np.float32);logn=np.log(var).astype(np.float32);mu=model['mu'].astype(np.float32);weights=model['weights'].astype(np.float32)
 piv=(1/np.maximum(pmf['var'].astype(np.float32),1e-5)).astype(np.float32);pln=np.log(np.maximum(pmf['var'].astype(np.float32),1e-5)).astype(np.float32);pmu=pmf['mu'].astype(np.float32);pw=pmf['weights'].astype(np.float32)
 entries=load_entries();counts=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-upstream-vocabulary-adapttrain.json'))
 build=AL.sequence_builder(model,pmf);seqs={}
 for w,v in counts.items():
  if v>=MINFREQ and w in entries:seqs[w]=build(w,entries)
 traces={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces-upstream/beam1/fulltrain/index.jsonl')}
 rows=[]
 for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-upstream-adapttrain-manifest.jsonl'):
  r=json.loads(x)
  if r['id'] in traces:r['trace']=traces[r['id']];rows.append(r)
 G.update(model=model,pmf=pmf,mu=mu,ivar=ivar,logn=logn,weights=weights,pmu=pmu,pivar=piv,plogn=pln,pw=pw,seqs=seqs,rows=rows)

def basefor(path):
 z,ta,tb=B.uv_detail(readwav(path),'uv','cep-energy',trim_rel=0.02,trim_pad=6)
 pad=np.pad(z,((6,6),(0,0)),mode='edge')
 return np.stack([np.concatenate([pad[i+j] for j in range(13)]) for i in range(len(z))],axis=0).astype(np.float32),ta,tb

def work(row):
 try:
  Z,ta,tb=basefor(row['path']);x=json.load(open(row['trace']['prefix']+'.final.json'))
  ev=[z for z in x.get('forced_events',[]) if not z.get('blank')];pieces=[z.get('piece','') for z in ev];groups=piece_groups(pieces);words=row['trace']['normalized_text'].split();segs=[];prev=0
  for e in ev:segs.append((prev,int(e['frame'])+1));prev=int(e['frame'])+1
  out=[]
  for wi,(ga,gb) in enumerate(groups):
   if wi>=len(words):break
   w=words[wi]
   if w not in G['seqs'] or ga>=len(segs) or gb-1>=len(segs):continue
   ea=segs[ga][0];eb=segs[gb-1][1];fa=max(0,int(round(ea*4-14-ta)));fb=min(len(Z),max(fa+2,int(round(eb*4-14-ta))))
   if fb-fa<4:continue
   seq,typ,fbk,miss=G['seqs'][w];c=AL.strict_cost_mixed(Z[fa:fb],np.array(seq,dtype=np.int64),np.array(typ,dtype=np.int64),G['mu'],G['ivar'],G['logn'],G['weights'],G['pmu'],G['pivar'],G['plogn'],G['pw'])
   
   if np.isfinite(c) and (fb-fa)>=len(seq):out.append((w,float(c),int(fb-fa),int(fbk)))
  return row['id'],out,None
 except Exception as e:return row.get('id','?'),[],repr(e)

def main():
 t=time.time();setup();rows=G['rows'];print('setup rows',len(rows),'vocab',len(G['seqs']),flush=True)
 vals=collections.defaultdict(list);errs=[];done=0
 with Pool(14) as p:
  for rid,out,err in p.imap_unordered(work,rows,chunksize=2):
   done+=1
   if err:errs.append((rid,err))
   for w,c,T,fb in out:vals[w].append((c,T,fb))
   if done%200==0:print('done',done,'sec',time.time()-t,flush=True)
 stats={}
 for w,x in vals.items():
  a=np.array([z[0] for z in x]);dur=np.array([z[1] for z in x]);fbs=np.array([z[2] for z in x])
  stats[w]={'n':len(x),'cost_mean':float(a.mean()),'cost_median':float(np.median(a)),'cost_std':float(a.std()+1.0),'cost_mad':float(np.median(np.abs(a-np.median(a)))*1.4826+1.0),'cost_q10':float(np.quantile(a,.1)),'cost_q90':float(np.quantile(a,.9)),'dur_mean':float(dur.mean()),'dur_std':float(dur.std()+8.0),'fb_mean':float(fbs.mean())}
 out={'format':'antilexicon-costnorm-v1','minfreq':MINFREQ,'stats':stats,'errors':errs[:20],'nerrors':len(errs),'rows':len(rows),'provenance':'strict expanded-triphone Gaussian alignment cost on teacher true-word intervals, adapttrain speakers only'}
 pickle.dump(out,open('/tmp/antilexicon-costnorm-expanded-minfreq5.pkl','wb'))
 print(json.dumps({'words':len(stats),'occurrences':sum(v['n'] for v in stats.values()),'errors':len(errs),'sec':time.time()-t}),flush=True)
if __name__=='__main__':main()
