# Sparse exact bigram beam over the broad licensed Wikipedia vocabulary.
import sys,json,numpy as np,pickle
sys.path.insert(0,'/tmp')
from eval_unigram_beam_sweep import feat
from test_continuous_unigram_beam import build_lexicon,emissions_lexicon,filler_frames,norm
from bigram_beam_lib import decode_sparse_bigram
from test_boundary_shift_oracle import load_model
from build_fleurs_phone_rules import load_entries
lm=dict(np.load('/tmp/ruwiki-sparse-lm-alpha3.npz'));vocab=list(map(str,lm['vocab']));entries=load_entries();model,pmf,a=load_model('/tmp/triphone-gaussian-hiddenflux22-16-adapttrain.pkl');lex=build_lexicon(vocab,entries,model,pmf)
fm=pickle.load(open('/tmp/fleurs-phonebackoff-cross22-low35-filler.pkl','rb'));fargs=(fm['means'].astype(np.float32),(1/np.maximum(fm['variances'].astype(np.float32),1e-5)).astype(np.float32),np.log(np.maximum(fm['variances'].astype(np.float32),1e-5)).astype(np.float32),fm['log_weights'].astype(np.float32))
targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon']);rows=[json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl') if json.loads(x)['split']=='validation'];tr={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
print('vocab',len(vocab),'states',lex['nstates'],'edges',len(lm['edge_prev']),flush=True)
for r in [rows[2],rows[3]]:
 Z=feat(r);emi,emap=emissions_lexicon(Z,lex,*a);fc=filler_frames(Z,*fargs);reft=set(norm(tr[r['id']]['normalized_text']))&targets
 for lms in [2,5]:
  out=decode_sparse_bigram(Z,lex,emi,fc,lm,wip=50,fp=0,lmscale=lms,skip=10,emap=emap);ev=[]
  for (w,aa,bb),m in zip(out['events'],out['margins']):
   word=vocab[w]
   if word in targets:ev.append((word,aa,bb,round(m,2),'TRUE' if word in reft else 'FALSE'))
  print(r['id'],'lms',lms,'reft',sorted(reft),'targets',ev,'words',' '.join(vocab[w] for w,aa,bb in out['events'][:35]),flush=True)
