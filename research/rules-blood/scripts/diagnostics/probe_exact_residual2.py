import sys,pickle,numpy as np,os
sys.path.insert(0,'/tmp')
import row_duration_scan_lib
from test_posterior_scan_row0 import posterior_scores
from test_residual_scoring import resid
pm=pickle.load(open('/tmp/cont-exactback-posterior-pca32-cw0-off22durfix-min50-logtemp.pkl','rb'))
cache={}
for sel,w,a,b,comps in [(7,'это',543,563,['это','сша','тесты']),(7,'заявление',596,646,['заявление','президент','гелий']),(0,'назад',96,131,['назад','глаза','тысячи']),(0,'сказал',285,313,['сказал','сказок','сказано']),(0,'что',321,337,['что','уже'])]:
 if sel not in cache:
  row=row_duration_scan_lib.build_row(sel,['что']);cache[sel]=(row,posterior_scores(row['Z'],pm))
 row,P=cache[sel];print('\n',sel,w)
 for ww in comps:
  r,raw,lc,c=resid(row,pm,P,ww,a,b);print(ww,'raw',round(float(raw),1),'loop',round(float(lc),1),'res',round(float(r),1))
