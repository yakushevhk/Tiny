import sys,pickle,numpy as np,time
sys.path.insert(0,'/tmp')
import row_duration_scan_lib,probe_boundback_scan as pb,explicit_russian_g2p as rg2p
from test_posterior_scan_row0 import posterior_scores
from loop_weighted_phonot_lib import loopcost2,word_phono_cost
TRSCALE=0.5
pm=pickle.load(open('/tmp/cont-phonephase-posterior-pca32-cw0.pkl','rb'))
def pron(w):
 if w in pb.g['entries']:return pb.g['entries'][w]
 if w in pb.g.get('allentries',{}):return pb.g['allentries'][w]
 return rg2p.variants(w)[0]
for sel in [0,7]:
 fn=f'/tmp/reslat-{sel}-div4ms.pkl';x=pickle.load(open(fn,'rb'))
 row=row_duration_scan_lib.build_row(sel,['что']);P=posterior_scores(row['Z'],pm);names=list(pm['names'])
 cache={};pcache={};t0=time.time()
 for c in x['candidates']:
  key=(c['a'],c['b'])
  if key not in cache:cache[key]=loopcost2(P[c['a']:c['b']+1],names,trscale=TRSCALE)
  w=c['w']
  if w not in pcache:pcache[w]=word_phono_cost(pron(w))
  c['loopcost_unweighted_phonot']=c.get('loopcost');c['loopcost']=float(cache[key]);c['residual_unweighted_phonot']=c.get('residual')
  c['phonocost']=float(pcache[w]);c['residual']=float(c['raw']+TRSCALE*pcache[w]-cache[key]);c['respf']=float(c['residual']/max(1,c['b']-c['a']+1));c['freebackground']='weighted-lexical-phone-bigram-noself-v1-tr0.5'
 x['freebackground']='weighted-lexical-phone-bigram-noself-v1-tr0.5'
 pickle.dump(x,open(fn,'wb'))
 print(sel,'updated',len(x['candidates']),'intervals',len(cache),'sec',time.time()-t0)
 for w in ['заявление','это','назад','сказал','сказок','что','вне','мне','гелий','сказано','солнца']:
  cc=[c for c in x['candidates'] if c['w']==w]
  if cc:print(' ',w,[(c['a'],c['b'],round(c['residual'],1)) for c in sorted(cc,key=lambda z:z['residual'])[:4]])
