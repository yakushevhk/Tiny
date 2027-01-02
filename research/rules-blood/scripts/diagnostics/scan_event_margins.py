# Detailed scan scores/margins for decoded events; multiprocess diagnostic.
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
def work(ev):
 rid,word,aa,bb,hit=ev;r=G['rows'][rid];Z,ta=feat_ta(r);fcs=prep_scan(Z,G['fm']);entries=G['entries'];cand=[word]+[z['word'] for z in G['neighbors'].get(word,[]) if z['word'] in entries]+sorted(G['targets']);cand=list(dict.fromkeys(cand))[:192]
 lex=build_lexicon(cand,entries,G['model'],G['pmf'],per=2);lo=max(0,aa-15);hi=min(len(Z),bb+16);zz=Z[lo:hi];ff=fcs[lo:hi];sc=[]
 for ci,w in enumerate(cand):
  ids=np.where(lex['wid']==ci)[0]
  if len(ids):sc.append((float(LC.scanword(zz,lex['cls'][ids].astype(np.int64),lex['typ'][ids].astype(np.int64),*G['a'],ff,20.0)),w))
 sc.sort(reverse=True);rank=next((i+1 for i,z in enumerate(sc) if z[1]==word),999);ts=next((s for s,w in sc if w==word),-999);best=sc[0];second=sc[1] if len(sc)>1 else (0,'')
 return (rid,word,aa,bb,hit,rank,ts,best[1],best[0],second[1],second[0],ts-second[0])
def main():
 global G
 model=pickle.load(open('/tmp/triphone-gaussian-blanksplit22-16-adapttrain.pkl','rb'));pmf=pickle.load(open('/tmp/fleurs-phone-backoff-blanksplit22-mix16.pkl','rb'));var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1
 a=(model['mu'].astype(np.float32),(1/var).astype(np.float32),np.log(var).astype(np.float32),model['weights'].astype(np.float32),pmf['mu'].astype(np.float32),(1/np.maximum(pmf['var'],1e-5)).astype(np.float32),np.log(np.maximum(pmf['var'],1e-5)).astype(np.float32),pmf['weights'].astype(np.float32))
 targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon']);rows={json.loads(x)['id']:json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl') if json.loads(x)['split']=='validation'}
 G={'model':model,'pmf':pmf,'a':a,'targets':targets,'rows':rows,'entries':load_entries(),'neighbors':pickle.load(open(os.environ.get('ANTI','/tmp/antilexicon-neighbors-msw100-v4.pkl'),'rb'))['neighbors'],'fm':pickle.load(open('/tmp/fleurs-lowenergy-filler-robust22-kmeans16.pkl','rb'))}
 ev=[]
 for bp in sorted(glob.glob(os.environ.get('BEAMGLOB','/tmp/beam-config-toldur2p*-*.pkl'))):
  x=pickle.load(open(bp,'rb'))
  for word,(wi,aa,bb) in zip(x['words'],x['events']):
   if word in targets:
    hit=any(word==rw and overlap(aa,bb,ra,rb)>=5 for rw,ra,rb in x['refs']);anyhit=any(overlap(aa,bb,ra,rb)>=5 for rw,ra,rb in x['refs']);ev.append((x['row'],word,aa,bb,hit or anyhit))
 with mp.Pool(min(8,len(ev))) as p:res=p.map(work,ev)
 for z in sorted(res,key=lambda x:(x[0],x[2])):print(*z)
 pickle.dump(res,open('/tmp/event-scan-margins.pkl','wb'))
if __name__=='__main__':main()
