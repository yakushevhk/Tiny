import sys,pickle,numpy as np
sys.path.insert(0,'/tmp')
import row_duration_scan_lib,debug_canonical_forced2 as d
from test_posterior_scan_row0 import posterior_scores
from test_filler_weighted_loop import loopcostfill,resid
from loop_weighted_phonot_lib import word_phono_cost
import probe_boundback_scan as pb,explicit_russian_g2p as rg2p
pm=pickle.load(open('/tmp/cont-phonephase-blankfiller-posterior-pca32-cw0.pkl','rb'))
def pron(w):
 if w in pb.g['entries']:return pb.g['entries'][w]
 if w in pb.g.get('allentries',{}):return pb.g['allentries'][w]
 return rg2p.variants(w)[0]
for sel,items in [(0,[('сказал',284,313),('сказал',284,319),('сказано',284,328),('что',320,337)]),(7,[('это',544,569),('этой',544,573),('заявление',596,646),('гелий',584,621),('вне',624,647)])]:
 row=row_duration_scan_lib.build_row(sel,['что']);P=posterior_scores(row['Z'],pm);print('SEL',sel)
 for w,a,b in items:
  vals=[]
  for fs in [0,2,5]:
   raw,fill,margin,counts,phones=d.align_word(row,pm,w,3,a,b,prior=0)
   lc=loopcostfill(P[a:b+1],list(pm['names']),fswitch=fs)
   vals.append((fs,round(float(raw+0.5*word_phono_cost(pron(w))-lc),1),round(float(raw),1),round(float(lc),1)))
  print(w,a,b,vals)
