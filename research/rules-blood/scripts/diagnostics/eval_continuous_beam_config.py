# Configurable continuous sparse-bigram beam diagnostic. Prints full word chains, not only target events.
import sys,json,numpy as np,pickle,os
sys.path.insert(0,'/tmp');sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
exec(open('/tmp/eval_sparse_beam_grid.py').read().split('lm=dict(')[0])
# The exec prefix defines robust feature/interval helpers. Rebuild all model-specific state explicitly.
from test_continuous_unigram_beam import build_lexicon,emissions_lexicon,filler_frames,norm
from bigram_beam_lib import decode_sparse_bigram
from build_fleurs_phone_rules import load_entries

def load_model_pickle(modelpath,pmfpath):
 model=pickle.load(open(modelpath,'rb'));pmf=pickle.load(open(pmfpath,'rb'))
 var=np.maximum(model['var']*float(os.environ.get('VARSCALE','0.75'))-0.03,1e-5)+0.1
 arrays=(model['mu'].astype(np.float32),(1/var).astype(np.float32),np.log(var).astype(np.float32),model['weights'].astype(np.float32),pmf['mu'].astype(np.float32),(1/np.maximum(pmf['var'],1e-5)).astype(np.float32),np.log(np.maximum(pmf['var'],1e-5)).astype(np.float32),pmf['weights'].astype(np.float32))
 return model,pmf,arrays

def main():
 modelpath=os.environ.get('MODEL','/tmp/triphone-gaussian-blankaware22-16-adapttrain.pkl')
 pmfpath=os.environ.get('PMF','/tmp/fleurs-phone-backoff-blankaware22-mix16.pkl')
 fillerpath=os.environ.get('FILLER','/tmp/fleurs-compact-oov-low-filler-robust22-v2-k16.pkl')
 wip=float(os.environ.get('WIP','50'));fp=float(os.environ.get('FP','20'));lms=float(os.environ.get('LMS','2'));skip=float(os.environ.get('SKIP','10'));advpen=float(os.environ.get('ADVPEN','20'));framepen=float(os.environ.get('FRAMEPEN','0'))
 limit=int(os.environ.get('LIMIT','8'))
 lm=dict(np.load(os.environ.get('LM','/tmp/ruwiki-sparse-lm-alpha3.npz')));vocab=list(map(str,lm['vocab']));entries=load_entries();model,pmf,a=load_model_pickle(modelpath,pmfpath)
 # Optional constrained compositional unknown-speech loop: each pseudo-unit is
 # one explicit phone chain using context-marginalized backoff acoustics. Zero-cost
 # transitions connect phones arbitrarily, while a per-phone insertion cost controls
 # oversegmentation. This is a finite-state antiword/background path, not a neural model.
 phoneloop=os.environ.get('PHONELOOP','0')=='1';phonepen=float(os.environ.get('PHONEPEN','20'))
 if phoneloop:
  entries=dict(entries);baseV=len(vocab);pseudo=[]
  for ph in pmf['phones']:
   tok='<ph_'+ph+'>';entries[tok]=[ph];pseudo.append(tok)
  vocab=vocab+pseudo;V2=len(vocab);P=len(pseudo)
  lm={k:(v.copy() if hasattr(v,'copy') else v) for k,v in lm.items()}
  lm['vocab']=np.array(vocab,dtype=str);lm['unigram']=np.concatenate([lm['unigram'],np.zeros(P,dtype=np.float32)])
  lm['rowconst']=np.concatenate([lm['rowconst'],np.zeros(P,dtype=np.float32)])
  lm['up']=np.concatenate([lm['up'],np.full(P,1e-12,dtype=np.float32)])
  ep=[];en=[];ec=[]
  # every real/pseudo predecessor can enter every pseudo phone; pseudo phones can
  # return to any lexical word or continue to any phone. Explicit insertion cost
  # is carried by per-word wip, so these finite edges themselves cost zero.
  phonectx=os.environ.get('PHONECTX','0')=='1'
  if phonectx:
   # Explicit phonotactic phone bigram costs estimated offline from licensed
   # Wikipedia unigram frequencies plus the open MFA pronunciation lexicon.
   phones=list(pmf['phones']);Vph=len(phones)
   pb=np.load('/tmp/ruwiki-mfa-phone-bigram.npz')
   pcost=pb['costs'];icost=pb['initial_costs']
   for pi,ph in enumerate(phones):
    srci=baseV+pi
    for pj in range(Vph):
     ep.append(srci);en.append(baseV+pj);ec.append(float(pcost[pi,pj]))
    # unknown -> known boundary is neutral in this compact control
    for ri in range(baseV):ep.append(srci);en.append(ri);ec.append(0.0)
   for ri in range(baseV):
    for pj in range(Vph):ep.append(ri);en.append(baseV+pj);ec.append(float(icost[pj]))
  else:
   for pi in range(baseV,V2):
    ep.extend([pi]*V2);en.extend(range(V2));ec.extend([0.0]*V2)
   for ri in range(baseV):
    ep.extend([ri]*P);en.extend(range(baseV,V2));ec.extend([0.0]*P)
  lm['edge_prev']=np.concatenate([lm['edge_prev'],np.array(ep,dtype=np.int32)])
  lm['edge_next']=np.concatenate([lm['edge_next'],np.array(en,dtype=np.int32)])
  lm['edge_cost']=np.concatenate([lm['edge_cost'],np.array(ec,dtype=np.float32)])
  wiparr=np.full(V2,wip,dtype=np.float32);wiparr[baseV:]=phonepen
  pfp=float(os.environ.get("PFRAMEPEN","0"));framepenarr=np.full(V2,framepen,dtype=np.float32);framepenarr[baseV:]=pfp
 else:wiparr=wip;framepenarr=framepen
 lex=build_lexicon(vocab,entries,model,pmf,per=int(os.environ.get("PER","2")))
 fm=pickle.load(open(fillerpath,'rb'));fargs=(fm['means'].astype(np.float32),(1/np.maximum(fm['variances'].astype(np.float32),1e-5)).astype(np.float32),np.log(np.maximum(fm['variances'].astype(np.float32),1e-5)).astype(np.float32),fm['log_weights'].astype(np.float32))
 targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
 rows=[json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl') if json.loads(x)['split']=='validation'];tr={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
 print('config',modelpath,pmfpath,fillerpath,'param',wip,fp,lms,skip,advpen,framepen,'vocab',len(vocab),'states',lex['nstates'],flush=True)
 # select the same deterministic mix of first positive and target-free rows
 pos=[];neg=[]
 for rr in rows:
  rr_refs=[x for x in target_intervals(rr,tr[rr['id']],0) if x[0] in targets]
  if rr_refs and len(pos)<int(os.environ.get("NPOS","4")):pos.append(rr)
  elif not rr_refs and len(neg)<int(os.environ.get("NNEG","4")):neg.append(rr)
  if len(pos)>=int(os.environ.get("NPOS","4")) and len(neg)>=int(os.environ.get("NNEG","4")):break
 sel=(pos+neg)[:limit]
 for r in sel:
  Z,ta=feat_ta(r);refs=[x for x in target_intervals(r,tr[r['id']],ta) if x[0] in targets]
  emi,emap=emissions_lexicon(Z,lex,*a);fc=filler_frames(Z,*fargs)
  durpen=float(os.environ.get('DURPEN','0'));durlow=float(os.environ.get('DURLOW','2.0'));durhigh=float(os.environ.get('DURHIGH','8.0'))
  if durpen>0:
   npharr=np.array([len(entries.get(w,[x])) for w,x in zip(vocab,[1]*len(vocab))],dtype=np.float32)
   durmin=npharr*durlow;durmax=npharr*durhigh
  else:durmin=durmax=None
  out=decode_sparse_bigram(Z,lex,emi,fc,lm,wip=wiparr,fp=fp,lmscale=lms,skip=skip,emap=emap,advpen=advpen,framepen=framepenarr,durmin=durmin,durmax=durmax,durpen=durpen)
  words=[vocab[w] for w,aa,bb in out['events']]
  tev=[]
  for w,aa,bb in out['events']:
   word=vocab[w]
   if word in targets:
    good=any(word==rw and overlap(aa,bb,ra,rb)>=0.3 for rw,ra,rb in refs);tev.append((word,aa,bb,good))
  print('ROW',r['id'],'refs',refs,'targets',tev,'words',' '.join(words),flush=True)
  pickle.dump({'row':r['id'],'events':out['events'],'margins':out['margins'],'refs':refs,'words':words,'endnow':out['endnow'],'final_source':out['final_source'],'decoder_score':out['score']},open(f'/tmp/beam-config-{os.environ.get("TAG","x")}-{r["id"]}.pkl','wb'))
if __name__=='__main__':main()
