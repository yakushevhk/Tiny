# Context-phrase rescue diagnostic: scan strongest left-context+target finite chains.
import sys,json,pickle,numpy as np,glob,os,multiprocessing as mp
sys.path.insert(0,'/tmp');sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import test_local_target_competition as LC
from test_continuous_unigram_beam import build_lexicon
from build_fleurs_phone_rules import load_entries
exec(open('/tmp/eval_sparse_beam_grid.py').read().split('lm=dict(')[0])

def prep_scan(Z,fm):
 fv=np.maximum(fm['variances'],1e-5);fmu=fm['means'].astype(np.float32);fivar=(1/fv).astype(np.float32);flogn=np.log(fv).astype(np.float32);flogw=fm['log_weights'].astype(np.float32);out=[]
 for x in Z:
  vals=[]
  for q in range(len(fmu)):
   d=x-fmu[q];vals.append(float(flogw[q]-0.5*np.sum(flogn[q]+d*d*fivar[q])))
  out.append(-max(vals))
 return np.array(out,dtype=np.float32)
def overlap(a,b,c,d):return max(0,min(b,d)-max(a,c)+1)
def scanword(zz,seq,typ,fcs):
 return float(LC.scanword(zz,seq.astype(np.int64),typ.astype(np.int64),*G['a'],fcs,20.0))
def work(ev):
 rid,word,aa,bb,hit=ev;r=G['rows'][rid];Z,ta=feat_ta(r);fcs=prep_scan(Z,G['fm']);entries=G['entries']
 lo=max(0,aa-55);hi=min(len(Z),bb+20);zz=Z[lo:hi];ff=fcs[lo:hi]
 ent=dict(entries);vocab=[word];meta=G['ctxmeta'].get(word,{});preds=meta.get('pred',[])[:int(os.environ.get('NCTX','12'))]
 for ci,cw in enumerate(preds):
  tok='<ctx'+str(ci)+'>';ent[tok]=[str(x) for x in entries.get(cw,[])]+[str(x) for x in entries[word]];vocab.append(tok)
 if not all(x in entries for x in [word]):return None
 lex=build_lexicon(vocab,ent,G['model'],G['pmf'],per=2)
 ids=np.where(lex['wid']==0)[0];ts=scanword(zz,lex['cls'][ids],lex['typ'][ids],ff)
 vals=[]
 for vi in range(1,len(vocab)):
  ids=np.where(lex['wid']==vi)[0]
  if len(ids):vals.append((scanword(zz,lex['cls'][ids],lex['typ'][ids],ff),preds[vi-1]))
 vals.sort(reverse=True);best=vals[0] if vals else (0,'')
 return (rid,word,aa,bb,hit,ts,best[1],best[0],best[0]-ts)
def main():
 global G
 model=pickle.load(open('/tmp/triphone-gaussian-blanksplit22-16-adapttrain.pkl','rb'));pmf=pickle.load(open('/tmp/fleurs-phone-backoff-blanksplit22-mix16.pkl','rb'));var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1
 a=(model['mu'].astype(np.float32),(1/var).astype(np.float32),np.log(var).astype(np.float32),model['weights'].astype(np.float32),pmf['mu'].astype(np.float32),(1/np.maximum(pmf['var'],1e-5)).astype(np.float32),np.log(np.maximum(pmf['var'],1e-5)).astype(np.float32),pmf['weights'].astype(np.float32))
 targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon']);rows={json.loads(x)['id']:json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl') if json.loads(x)['split']=='validation'}
 ctx=pickle.load(open('/tmp/target-context-v1.pkl','rb'))
 G={'model':model,'pmf':pmf,'a':a,'rows':rows,'entries':load_entries(),'fm':pickle.load(open('/tmp/fleurs-lowenergy-filler-robust22-kmeans16.pkl','rb')),'ctxmeta':ctx['meta']}
 ev=[]
 for bp in sorted(glob.glob(os.environ.get('BEAMGLOB','/tmp/beam-config-toldur2p*-*.pkl'))):
  x=pickle.load(open(bp,'rb'))
  for word,(wi,aa,bb) in zip(x['words'],x['events']):
   if word in targets:
    hit=any(word==rw and overlap(aa,bb,ra,rb)>=5 for rw,ra,rb in x['refs']);anyhit=any(overlap(aa,bb,ra,rb)>=5 for rw,ra,rb in x['refs']);ev.append((x['row'],word,aa,bb,hit or anyhit))
 with mp.Pool(min(8,len(ev))) as p:res=[z for z in p.map(work,ev) if z]
 for z in sorted(res,key=lambda x:(x[0],x[2])):print(*z)
 pickle.dump(res,open('/tmp/event-context-boost.pkl','wb'))
if __name__=='__main__':main()
