# Diagnostic: can explicit Gaussian scans identify the immediate left context word
# before a target using only a compact target-specific predecessor inventory?
# True predecessor inclusion makes this an upper-bound acoustic-context diagnostic,
# not runtime evidence.
import sys,json,pickle,numpy as np,os,multiprocessing as mp
sys.path.insert(0,'/tmp');sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
exec(open('/tmp/eval_sparse_beam_grid.py').read().split('lm=dict(')[0])
from test_continuous_unigram_beam import build_lexicon
from build_fleurs_phone_rules import load_entries
from test_local_target_competition import scanword

def setup():
 model=pickle.load(open('/tmp/triphone-gaussian-blanksplit22-16-adapttrain.pkl','rb'));pmf=pickle.load(open('/tmp/fleurs-phone-backoff-blanksplit22-mix16.pkl','rb'))
 var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1
 mu=model['mu'].astype(np.float32);ivar=(1/var).astype(np.float32);logn=np.log(var).astype(np.float32);weights=model['weights'].astype(np.float32)
 pv=np.maximum(pmf['var'],1e-5);pmu=pmf['mu'].astype(np.float32);pivar=(1/pv).astype(np.float32);plogn=np.log(pv).astype(np.float32);pw=pmf['weights'].astype(np.float32)
 entries=load_entries()
 fm=pickle.load(open('/tmp/fleurs-lowenergy-filler-robust22-kmeans16.pkl','rb'));fv=np.maximum(fm['variances'],1e-5)
 return (model,pmf,mu,ivar,logn,weights,pmu,pivar,plogn,pw,entries,fm['means'].astype(np.float32),(1/fv).astype(np.float32),np.log(fv).astype(np.float32),fm['log_weights'].astype(np.float32))
G=None
def init():global G;G=setup()
def fc(Z):
 model,pmf,mu,ivar,logn,weights,pmu,pivar,plogn,pw,entries,fmu,fivar,flogn,flogw=G
 out=np.empty(len(Z),dtype=np.float32)
 for i,x in enumerate(Z):
  best=1e30
  for q in range(len(fmu)):
   d=x-fmu[q];c=float(flogw[q]-0.5*np.sum(flogn[q]+d*d*fivar[q]))
   if -c<best:best=-c
  out[i]=best
 return out
def work(job):
 rid,j,aa,bb,target,prev,nxt=job
 model,pmf,mu,ivar,logn,weights,pmu,pivar,plogn,pw,entries,fmu,fivar,flogn,flogw=G
 rows={json.loads(x)['id']:json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl') if json.loads(x)['split']=='validation'}
 r=rows[rid];Z,ta=feat_ta(r);fcs=fc(Z)
 meta=pickle.load(open('/tmp/target-context-v1.pkl','rb'))['meta'].get(target,{})
 cand=[]
 if prev:cand.append(prev)
 for w in meta.get('pred',[])[:12]:
  if w in entries and w not in cand:cand.append(w)
 for w in ['в','со','к','то','что','это','и','на']:
  if w in entries and w not in cand:cand.append(w)
 cand=cand[:24]
 lex=build_lexicon(cand,entries,model,pmf,per=2)
 result={}
 for width in [25,40,60]:
  a0=max(0,aa-width);b0=min(len(Z),aa+3);zz=Z[a0:b0];ff=fcs[a0:b0];sc=[]
  for wi,w in enumerate(cand):
   ids=np.where(lex['wid']==wi)[0];seq=lex['cls'][ids].astype(np.int64);typ=lex['typ'][ids].astype(np.int64)
   ac=float(scanword(zz,seq,typ,mu,ivar,logn,weights,pmu,pivar,plogn,pw,ff,bpen=20.0))
   sc.append((w,ac,len(entries[w])))
  result[width]=sc
 return (rid,j,target,prev,nxt,aa,bb,result)
def main():
 rows=[json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl') if json.loads(x)['split']=='validation']
 tr={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
 targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
 jobs=[]
 for r in rows:
  Z,ta=feat_ta(r);ints=target_intervals(r,tr[r['id']],ta)
  for j,(w,a,b) in enumerate(ints):
   if w not in targets or j==0:continue
   jobs.append((r['id'],j,a,b,w,ints[j-1][0],ints[j+1][0] if j+1<len(ints) else ''))
 lim=int(os.environ.get('N','100'));jobs=jobs[:lim]
 print('jobs',len(jobs),flush=True)
 with mp.Pool(int(os.environ.get('JOBS','8')),initializer=init) as pool:res=pool.map(work,jobs,chunksize=1)
 pickle.dump(res,open('/tmp/context-word-scan-oracle.pkl','wb'))
 for width in [25,40,60]:
  for normmode in ['raw','perphone']:
   top=tot=top3=0;marg=[]
   for rid,j,tgt,prev,nxt,aa,bb,rr in res:
    sc=rr[width]
    key=lambda z:z[1]/(z[2] if normmode=='perphone' else 1)
    ranked=sorted(sc,key=key,reverse=True);tot+=1;top+=ranked[0][0]==prev;top3+=any(z[0]==prev for z in ranked[:3])
    if prev:
     tru=[key(z) for z in sc if z[0]==prev];oth=[key(z) for z in sc if z[0]!=prev]
     if tru and oth:marg.append(tru[0]-max(oth))
   print(width,normmode,'top',top,'/',tot,top/tot,'top3',top3/tot,'marginmean',float(np.mean(marg)),'posfrac',float(np.mean(np.array(marg)>0)))
if __name__=='__main__':main()
