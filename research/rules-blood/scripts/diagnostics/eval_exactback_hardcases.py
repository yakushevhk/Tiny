import sys,pickle,numpy as np,os
sys.path.insert(0,'/tmp')
import row_duration_scan_lib,debug_canonical_forced2 as d
from test_posterior_scan_row0 import posterior_scores
import loop_weighted_phonot_lib as wpl
pm=pickle.load(open(os.environ.get('POST','/tmp/cont-exactback-posterior-pca32-cw0-off22durfix-min50.pkl'),'rb'))
trs=0.5
def score(row,P,w,a,b):
 raw,counts,phones,units=d.align_word_precomputed_exact(row,pm,P,w,3,a,b)
 return float(raw+trs*wpl.word_phono_cost(wpl.pron(w))),counts,units
cases=[(7,'это',543,563,['это','эта','сша','тесты','что','мне']),(7,'заявление',596,646,['заявление','президент','мне','тесты','гелий']),(0,'назад',96,131,['назад','глаза','тысячи']),(0,'сказал',285,313,['сказок','сказал','сказано']),(0,'что',321,337,['что','уже']),(0,'солнца',574,592,['ан','солнца','сказал'])]
cache={}
for sel,cw,a,b,words in cases:
 if sel not in cache:
  row=row_duration_scan_lib.build_row(sel,['что']);cache[sel]=(row,posterior_scores(row['Z'],pm))
 row,P=cache[sel];vals=[]
 for w in words:
  try:
   v,c,u=score(row,P,w,a,b);vals.append((w,round(v,1)))
  except Exception as e:vals.append((w,'ERR'+str(e)[:40]))
 print(sel,cw,sorted(vals,key=lambda x:x[1] if isinstance(x[1],float) else 999))
