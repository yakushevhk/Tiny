# Oracle ceiling for explicit left/right bigram context in filler-normalized local scans.
# Uses teacher-forced reference intervals only to measure whether the scoring rule can
# discriminate morphological neighbors when boundaries/context are known; it is not runtime evidence.
import sys,json,pickle,numpy as np,os,multiprocessing as mp
sys.path.insert(0,'/tmp');sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
exec(open('/tmp/eval_sparse_beam_grid.py').read().split('lm=dict(')[0])
from test_continuous_unigram_beam import build_lexicon
from build_fleurs_phone_rules import load_entries
from test_local_target_competition import scanword

def lmcost(lm,ix,prev,nxt):
 pi=ix.get(prev);ni=ix.get(nxt)
 if pi is None or ni is None:return float(lm['unigram'][ni]) if ni is not None else 20.0
 m=(lm['edge_prev']==pi)&(lm['edge_next']==ni)
 if m.any():return float(lm['edge_cost'][m][0])
 return float(lm['rowconst'][pi]-np.log(float(lm['alpha']))-np.log(float(lm['up'][ni])))

def setup():
 model=pickle.load(open('/tmp/triphone-gaussian-blanksplit22-16-adapttrain.pkl','rb'));pmf=pickle.load(open('/tmp/fleurs-phone-backoff-blanksplit22-mix16.pkl','rb'))
 var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1
 mu=model['mu'].astype(np.float32);ivar=(1/var).astype(np.float32);logn=np.log(var).astype(np.float32);weights=model['weights'].astype(np.float32)
 pv=np.maximum(pmf['var'],1e-5);pmu=pmf['mu'].astype(np.float32);pivar=(1/pv).astype(np.float32);plogn=np.log(pv).astype(np.float32);pw=pmf['weights'].astype(np.float32)
 entries=load_entries();words=[];lex=None
 fm=pickle.load(open('/tmp/fleurs-lowenergy-filler-robust22-kmeans16.pkl','rb'));fv=np.maximum(fm['variances'],1e-5)
 fmu=fm['means'].astype(np.float32);fivar=(1/fv).astype(np.float32);flogn=np.log(fv).astype(np.float32);flogw=fm['log_weights'].astype(np.float32)
 return (mu,ivar,logn,weights,pmu,pivar,plogn,pw,entries,words,lex,fmu,fivar,flogn,flogw,model,pmf)
G=None
def init():global G;G=setup()
def fc(Z):
 mu,ivar,logn,weights,pmu,pivar,plogn,pw,entries,words,lex,fmu,fivar,flogn,flogw,model,pmf=G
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
 mu,ivar,logn,weights,pmu,pivar,plogn,pw,entries,words,lex,fmu,fivar,flogn,flogw,model,pmf=G
 rows={json.loads(x)['id']:json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl') if json.loads(x)['split']=='validation'}
 r=rows[rid];Z,ta=feat_ta(r);fcs=fc(Z)
 neighbors=pickle.load(open('/tmp/antilexicon-neighbors-msw100-v5.pkl','rb'))
 cand=[target]+[z['word'] for z in neighbors.get(target,[]) if z['word'] in entries]+sorted(set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon']))
 cand=list(dict.fromkeys(cand))[:192]
 lm=dict(np.load('/tmp/ruwiki-sparse-lm-top10000-alpha3.npz'));v=list(map(str,lm['vocab']));ix={w:i for i,w in enumerate(v)}
 lex=build_lexicon(cand,entries,model,pmf,per=2)
 a0=max(0,aa-10);b0=min(len(Z),bb+11);zz=Z[a0:b0];ff=fcs[a0:b0]
 out=[]
 for wi,w in enumerate(cand):
  ids=np.where(lex['wid']==wi)[0];seq=lex['cls'][ids].astype(np.int64);typ=lex['typ'][ids].astype(np.int64)
  ac=float(scanword(zz,seq,typ,mu,ivar,logn,weights,pmu,pivar,plogn,pw,ff,bpen=20.0))
  lcl=(lmcost(lm,ix,prev,w) if prev else (float(lm['unigram'][ix[w]]) if w in ix else 20.0))
  lcr=(lmcost(lm,ix,w,nxt) if nxt else 0.0)
  out.append((w,ac,lcl,lcr))
 return (rid,j,target,prev,nxt,aa,bb,out)
def main():
 rows=[json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl') if json.loads(x)['split']=='validation']
 tr={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
 targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
 jobs=[]
 for r in rows:
  Z,ta=feat_ta(r);ints=target_intervals(r,tr[r['id']],ta)
  for j,(w,a,b) in enumerate(ints):
   if w not in targets:continue
   prev=ints[j-1][0] if j>0 else '';nxt=ints[j+1][0] if j+1<len(ints) else ''
   jobs.append((r['id'],j,a,b,w,prev,nxt))
 lim=int(os.environ.get('N','80'));jobs=jobs[:lim]
 print('jobs',len(jobs),flush=True)
 with mp.Pool(int(os.environ.get('JOBS','16')),initializer=init) as pool:res=pool.map(work,jobs,chunksize=1)
 pickle.dump(res,open('/tmp/oracle-context-scan.pkl','wb'))
 for beta in [0,10,20,30,50,80]:
  for mode in ['left','both']:
   win=tot=0
   for rid,j,tgt,prev,nxt,aa,bb,out in res:
    sc=[]
    for w,ac,lcl,lcr in out:
     sc.append((ac-beta*(lcl+(lcr if mode=='both' else 0.0)),w))
    win+=max(sc)[1]==tgt;tot+=1
   print('beta',beta,mode,'win',win,'/',tot,win/tot if tot else 0)
if __name__=='__main__':main()
