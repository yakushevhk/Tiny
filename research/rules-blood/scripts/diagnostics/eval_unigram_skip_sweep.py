# Controlled sweep of explicit phase-skip duration penalties in the continuous beam.
import sys,json
import numpy as np
sys.path.insert(0,'/tmp')
from eval_unigram_beam_sweep import setup,feat
from test_continuous_unigram_beam import emissions_parallel,filler_frames,decode,norm

def main(limit=8):
 entries,model,pmf,a,vocab,lex,uni,fargs,targetset=setup();rows=[]
 for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl'):
  r=json.loads(x)
  if r['split']=='validation':rows.append(r)
 traces={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
 params=[(wip,skip) for wip in [20,50] for skip in [1e30,10,25,50]]
 agg={(w,s):{'hit':0,'reftarget':0,'false':0,'dec':0,'events':0} for w,s in params}
 for ri,r in enumerate(rows[:limit]):
  Z=feat(r);emi=emissions_parallel(Z,lex['cls'],lex['typ'],*a);fc=filler_frames(Z,*fargs)
  reft=set(norm(traces[r['id']]['normalized_text']))&targetset
  print('row',r['id'],'targets',sorted(reft),flush=True)
  for wip,skip in params:
   out=decode(Z,lex,emi,fc,uni,wip=wip,fp=0,skip=skip);words=[vocab[w] for w,a,b in out['events']];dect=set(words)&targetset
   g=agg[(wip,skip)];g['hit']+=len(dect&reft);g['reftarget']+=len(reft);g['false']+=len(dect-reft);g['dec']+=len(dect);g['events']+=len(words)
   if ri<2:print('wip skip',wip,skip,'hit',sorted(dect&reft),'false',sorted(dect-reft),'words',' '.join(words[:40]),flush=True)
 for k,g in sorted(agg.items()):print('PARAM',k,'recall',g['hit'],'/',g['reftarget'],'false',g['false'],'dec',g['dec'],'events',g['events'],flush=True)
if __name__=='__main__':main()
