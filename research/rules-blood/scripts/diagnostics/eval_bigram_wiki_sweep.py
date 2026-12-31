# Small validation evaluation of exact bigram finite-state continuous beam.
import sys,json,pickle,collections,math,time
import numpy as np
sys.path.insert(0,'/tmp')
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from eval_unigram_beam_sweep import setup,feat
from test_continuous_unigram_beam import emissions_parallel,filler_frames,norm
from bigram_beam_lib import decode_bigram

def bigram_matrix(vocab):
 idx={w:i for i,w in enumerate(vocab)};uni=collections.Counter();bi=collections.Counter();prevc=collections.Counter()
 for line in open('/tmp/tiny-fleurs-teacher-traces-upstream/beam1/fulltrain/index.jsonl'):
  ws=norm(json.loads(line)['normalized_text']);uni.update(ws)
  for a,b in zip(ws,ws[1:]):bi[(a,b)]+=1;prevc[a]+=1
 N=sum(uni.values());V=len(uni)+1;alpha=3.0
 up=np.array([(uni[w]+1)/(N+V) for w in vocab],dtype=np.float64)
 B=np.zeros((len(vocab),len(vocab)),dtype=np.float32)
 for a,w in enumerate(vocab):
  den=prevc[w]+alpha
  for b,v in enumerate(vocab):
   p=(bi[(w,v)]+alpha*up[b])/den
   B[a,b]=-math.log(p)
 return B,uni

def main(limit=4):
 entries,model,pmf,a,vocab,lex,uni,fargs,targetset=setup();B=np.load('/tmp/ruwiki-bigram-vocab669-alpha3.npy');uni=np.load('/tmp/ruwiki-unigram-vocab669.npy')
 rows=[]
 for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl'):
  r=json.loads(x)
  if r['split']=='validation':rows.append(r)
 traces={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
 params=[(20,0,2),(20,0,5),(50,0,2),(50,0,5),(20,-2,3),(50,-2,3)]
 agg={(a,b,c):{'hit':0,'reftarget':0,'false':0,'dec':0,'events':0} for a,b,c in params}
 for ri,r in enumerate(rows[:limit]):
  Z=feat(r);emi=emissions_parallel(Z,lex['cls'],lex['typ'],*a);fc=filler_frames(Z,*fargs)
  refwords=norm(traces[r['id']]['normalized_text']);reft=set(refwords)&targetset
  print('row',r['id'],'ref',' '.join(refwords[:40]),'targets',sorted(reft),flush=True)
  for wip,fp,lms in params:
   out=decode_bigram(Z,lex,emi,fc,uni,B,wip=wip,fp=fp,lmscale=lms,skip=10);words=[vocab[w] for w,aa,bb in out['events']];dect=set(words)&targetset
   g=agg[(wip,fp,lms)];g['hit']+=len(dect&reft);g['reftarget']+=len(reft);g['false']+=len(dect-reft);g['dec']+=len(dect);g['events']+=len(words)
   print('param',wip,fp,lms,'hit',sorted(dect&reft),'false',sorted(dect-reft),'words',' '.join(words[:45]),flush=True)
 for k,g in sorted(agg.items()):print('PARAM',k,'recall',g['hit'],'/',g['reftarget'],'false',g['false'],'dec',g['dec'],'events',g['events'],flush=True)
if __name__=='__main__':main()
