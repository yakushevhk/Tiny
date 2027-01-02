# Diagnostic: does explicit local neighbor/filler competition separate true target events
# from false target hallucinations after the continuous finite-state beam?
import sys,json,numpy as np,pickle
sys.path.insert(0,'/tmp')
from eval_unigram_beam_sweep import feat
from test_continuous_unigram_beam import build_lexicon,emissions_lexicon,filler_frames,norm
from bigram_beam_lib import decode_sparse_bigram
from test_boundary_shift_oracle import load_model,make_builder
from build_fleurs_phone_rules import load_entries
import anti_lexicon_lib as AL
lm=dict(np.load('/tmp/ruwiki-sparse-lm-alpha3.npz'));vocab=list(map(str,lm['vocab']));entries=load_entries();model,pmf,a=load_model('/tmp/triphone-gaussian-hiddenflux22-16-adapttrain.pkl');lex=build_lexicon(vocab,entries,model,pmf);buildseq=make_builder(model,pmf,entries,'adaptive')
fm=pickle.load(open('/tmp/fleurs-phonebackoff-cross22-low35-filler.pkl','rb'));fargs=(fm['means'].astype(np.float32),(1/np.maximum(fm['variances'].astype(np.float32),1e-5)).astype(np.float32),np.log(np.maximum(fm['variances'].astype(np.float32),1e-5)).astype(np.float32),fm['log_weights'].astype(np.float32))
targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon']);neigh=pickle.load(open('/tmp/antilexicon-neighbors-msw100.pkl','rb'))['neighbors']
rows=[json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl') if json.loads(x)['split']=='validation'];tr={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
# deterministic mix: first positive rows with target references and first target-free rows
pos=[];neg=[]
for r in rows:
 reft=set(norm(tr[r['id']]['normalized_text']))&targets
 if reft and len(pos)<6:pos.append((r,reft))
 elif not reft and len(neg)<6:neg.append((r,reft))
 if len(pos)>=6 and len(neg)>=6:break
sel=pos+neg
print('rows',[(r['id'],bool(reft)) for r,reft in sel],flush=True)
cache={}
def costword(w,Zi):
 key=(w,len(Zi))
 if key not in cache:
  s,t,fb=buildseq(w,len(Zi));cache[key]=(np.array(s,dtype=np.int64),np.array(t,dtype=np.int64))
 s,t=cache[key]
 return AL.strict_cost_mixed(Zi,s,t,*a)
records=[]
for r,reft in sel:
 Z=feat(r);emi,emap=emissions_lexicon(Z,lex,*a);fc=filler_frames(Z,*fargs)
 out=decode_sparse_bigram(Z,lex,emi,fc,lm,wip=50,fp=0,lmscale=2,skip=10,emap=emap)
 ev=[]
 for (w,aa,bb),em in zip(out['events'],out['margins']):
  word=vocab[w]
  if word not in targets:continue
  Zi=Z[max(0,aa):min(len(Z),bb+1)]
  if len(Zi)<3:continue
  tc=float(costword(word,Zi));comps=[]
  for x in neigh.get(word,[])[:20]:
   nw=x['word']
   if nw in entries and nw!=word:
    cc=float(costword(nw,Zi))
    if cc<1e80:comps.append((cc,nw))
  bc,bw=min(comps) if comps else (999.0,'')
  fill=float(np.mean(fc[max(0,aa):min(len(Z),bb+1)]))
  truth=word in reft
  rec={'row':r['id'],'word':word,'true':truth,'aa':aa,'bb':bb,'dur':bb-aa+1,'beam_margin':float(em),'tc':tc,'bc':bc,'bw':bw,'neighbor_margin':tc-bc,'fill':fill,'fill_margin':tc-fill}
  records.append(rec);ev.append(rec)
 print('ROW',r['id'],'reft',sorted(reft),'targetevents',[(x['word'],x['true'],x['dur'],round(x['neighbor_margin'],2),x['bw'],round(x['fill_margin'],2),round(x['beam_margin'],2)) for x in ev],flush=True)
print('SUMMARY')
for field in ['neighbor_margin','fill_margin','beam_margin','tc','dur']:
 for lab in [True,False]:
  vals=np.array([x[field] for x in records if x['true']==lab],dtype=float)
  print(field,'true' if lab else 'false','n',len(vals),'q',np.round(np.quantile(vals,[0,.25,.5,.75,1]),2).tolist() if len(vals) else [])
# Simple threshold grid: accept target if neighbor margin below th and fill margin below fth.
for th in [-20,-10,-5,0,5,10,20]:
 for fth in [0,5,10,20,50]:
  acc=[x for x in records if x['neighbor_margin']<=th and x['fill_margin']<=fth]
  tp=sum(x['true'] for x in acc);fa=sum(not x['true'] for x in acc)
  if tp or fa:print('TH',th,fth,'accepted true',tp,'false',fa)
pickle.dump(records,open('/tmp/sparse-local-rescore-records.pkl','wb'))
