# Strict local competition for selected decoded events on blank-aware validation rows.
import sys,json,numpy as np,pickle
sys.path.insert(0,'/tmp');sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import anti_lexicon_lib as AL
src=open('/tmp/diag_filler_components.py').read();exec(src[:src.index('from test_continuous_unigram_beam import')])
from test_boundary_shift_oracle import make_builder
from build_fleurs_phone_rules import load_entries
model=pickle.load(open('/tmp/triphone-gaussian-robusttrim22-16-adapttrain.pkl','rb'));pmf=pickle.load(open('/tmp/fleurs-phone-backoff-robusttrim22-mix16.pkl','rb'));var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1;a=(model['mu'].astype(np.float32),(1/var).astype(np.float32),np.log(var).astype(np.float32),model['weights'].astype(np.float32),pmf['mu'].astype(np.float32),(1/np.maximum(pmf['var'],1e-5)).astype(np.float32),np.log(np.maximum(pmf['var'],1e-5)).astype(np.float32),pmf['weights'].astype(np.float32));entries=load_entries();buildseq=make_builder(model,pmf,entries,'adaptive')
rows=[json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl') if json.loads(x)['split']=='validation'];byid={r['id']:r for r in rows}
cache={}
def cost(w,Zi):
 key=(w,len(Zi))
 if key not in cache:
  s,t,fb=buildseq(w,len(Zi));cache[key]=(np.array(s,dtype=np.int64),np.array(t,dtype=np.int64))
 s,t=cache[key];return AL.strict_cost_mixed(Zi,s,t,*a)
for rid,aa,bb,cands in [('ru-0011-1516',241,259,['тем','всем','тема','сем']),('ru-0003-1615',288,300,['что','то','чтобы','это']),('ru-0006-1587',166,197,['этом','это','этот','этом']),('ru-0112-1598',102,123,['что','то','чтобы','это'])]:
 Z,ta=feat_ta(byid[rid]);Zi=Z[aa:bb+1];print(rid,aa,bb,[(w,round(float(cost(w,Zi)),2)) for w in cands if w in entries])
