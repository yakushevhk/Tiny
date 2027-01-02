# One-row validation of explicit prefix-trie beam against the same frontend/filler.
import os,sys,json,pickle,numpy as np,time
os.environ.setdefault('TRIMREL','1e-9')
exec(open('/tmp/probe_fast_verifier_notrim_batch.py').read().split('cases=')[0])
from trie_beam_lib import build_trie_lexicon,decode_trie_fc
from test_continuous_unigram_beam import emissions_lexicon,filler_frames
# combined one-sided continuous acoustic artifact, as in calibrated scan experiments
model=pickle.load(open('/tmp/triphone-gaussian-blanksplit22-combined16-adapttrain.pkl','rb'))
var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1
a=(model['mu'].astype(np.float32),(1/var).astype(np.float32),np.log(var).astype(np.float32),model['weights'].astype(np.float32),pmf['mu'].astype(np.float32),(1/np.maximum(pmf['var'],1e-5)).astype(np.float32),np.log(np.maximum(pmf['var'],1e-5)).astype(np.float32),pmf['weights'].astype(np.float32))
fm=pickle.load(open('/tmp/fleurs-lowenergy-filler-robust22-kmeans16.pkl','rb'));fargs=(fm['means'].astype(np.float32),(1/np.maximum(fm['variances'],1e-5)).astype(np.float32),np.log(np.maximum(fm['variances'],1e-5)).astype(np.float32),fm['log_weights'].astype(np.float32))
lm=dict(np.load('/tmp/ruwiki-sparse-lm-top20000-alpha3.npz'));vocab=list(map(str,lm['vocab']));entries=load_entries()
t0=time.time();lex=build_trie_lexicon(vocab,entries,model,pmf,per=2);print('lex',lex['nstates'],lex['nnodes'],'buildsec',round(time.time()-t0,2),flush=True)
rid=os.environ.get('ROW','ru-0003-1615');r=rows[rid];Z,ta=feat_ta(r);ascale=float(os.environ.get('ASCALE','1'))
t0=time.time();emi,emap=emissions_lexicon(Z,lex,*a);emi=emi*ascale;fc=filler_frames(Z,*fargs)*ascale
print('emisshape',emi.shape,'prepsec',round(time.time()-t0,2),flush=True)
t0=time.time();fh,endnow=decode_trie_fc(emi,fc,lex,lm,wip=float(os.environ.get('WIP','20')),fp=0.0,enter=0.0,exitp=0.0,lmscale=float(os.environ.get('LMS','3')),advpen=float(os.environ.get('ADVPEN','5')),emap=emap)
print('decode sec',round(time.time()-t0,2),'endnow',endnow.shape,flush=True)
# top lexical candidates by local minima/rank for quick comparison
for t in range(5,len(Z)):
 ids=np.argsort(endnow[t])[:5]
 if t%100==0:print('frame',t,[(vocab[int(i)],round(float(endnow[t,i]),1)) for i in ids if endnow[t,i]<1e20],flush=True)
pickle.dump({'row':rid,'endnow':endnow,'fhist':fh,'vocab':vocab},open(f'/tmp/trie-beam-{rid}.pkl','wb'))
