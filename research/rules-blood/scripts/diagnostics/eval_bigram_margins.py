# Inspect per-event finite-state margins for target acceptance on validation rows.
import sys,json,numpy as np
sys.path.insert(0,'/tmp')
from eval_unigram_beam_sweep import setup,feat
from test_continuous_unigram_beam import emissions_parallel,filler_frames,norm
from bigram_beam_lib import decode_bigram

def main(limit=8):
 entries,model,pmf,a,vocab,lex,uni,fargs,targetset=setup();B=np.load('/tmp/ruwiki-bigram-vocab669-alpha3.npy');uni=np.load('/tmp/ruwiki-unigram-vocab669.npy')
 rows=[json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl') if json.loads(x)['split']=='validation']
 tr={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
 for r in rows[:limit]:
  Z=feat(r);emi=emissions_parallel(Z,lex['cls'],lex['typ'],*a);fc=filler_frames(Z,*fargs)
  reft=set(norm(tr[r['id']]['normalized_text']))&targetset
  out=decode_bigram(Z,lex,emi,fc,uni,B,wip=50,fp=0,lmscale=2,skip=10)
  ev=[]
  for (w,aa,bb),m in zip(out['events'],out['margins']):
   word=vocab[w]
   if word in targetset:ev.append((word,aa,bb,round(m,2),'TRUE' if word in reft else 'FALSE'))
  print(r['id'],'reft',sorted(reft),'target_events',ev,flush=True)
if __name__=='__main__':main()
