# Compare frequency-5 anti-lexicon beam with broader frequency-3 licensed vocabulary on a few rows.
import sys,json,pickle,collections,math,time
import numpy as np
sys.path.insert(0,'/tmp')
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from eval_unigram_beam_sweep import feat
from eval_bigram_beam_sweep import bigram_matrix
from test_continuous_unigram_beam import build_lexicon,emissions_parallel,filler_frames,norm
from bigram_beam_lib import decode_bigram
from test_boundary_shift_oracle import load_model
from build_fleurs_phone_rules import load_entries

def main(limit=3):
 entries=load_entries();model,pmf,a=load_model('/tmp/triphone-gaussian-hiddenflux22-16-adapttrain.pkl')
 c=collections.Counter()
 for line in open('/tmp/tiny-fleurs-teacher-traces-upstream/beam1/fulltrain/index.jsonl'):c.update(norm(json.loads(line)['normalized_text']))
 targets=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'].keys()
 vocab=sorted(({w for w,v in c.items() if v>=3}|set(targets))&set(entries))
 print('vocab',len(vocab),flush=True)
 lex=build_lexicon(vocab,entries,model,pmf);print('states',lex['nstates'],flush=True)
 uni=np.load('/tmp/ruwiki-unigram.npy')
 B=np.load('/tmp/ruwiki-bigram-alpha3.npy')

 fm=pickle.load(open('/tmp/fleurs-phonebackoff-cross22-low35-filler.pkl','rb'));fargs=(fm['means'].astype(np.float32),(1/np.maximum(fm['variances'].astype(np.float32),1e-5)).astype(np.float32),np.log(np.maximum(fm['variances'].astype(np.float32),1e-5)).astype(np.float32),fm['log_weights'].astype(np.float32))
 rows=[]
 for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl'):
  r=json.loads(x)
  if r['split']=='validation':rows.append(r)
 traces={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
 targetset=set(targets)
 for r in rows[:limit]:
  Z=feat(r);t0=time.time();emi=emissions_parallel(Z,lex['cls'],lex['typ'],*a);fc=filler_frames(Z,*fargs);print('row',r['id'],'emis sec',time.time()-t0,flush=True)
  reft=set(norm(traces[r['id']]['normalized_text']))&targetset
  for wip,fp,lms in [(20,0,2),(50,0,2),(20,-2,2)]:
   out=decode_bigram(Z,lex,emi,fc,uni,B,wip=wip,fp=fp,lmscale=lms);words=[vocab[w] for w,a,b in out['events']];dect=set(words)&targetset
   print('param',wip,fp,lms,'hit',sorted(dect&reft),'false',sorted(dect-reft),'ref',sorted(reft),'words',' '.join(words[:60]),flush=True)
if __name__=='__main__':main()
