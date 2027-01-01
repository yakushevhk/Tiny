import sys,pickle
sys.path.insert(0,'/tmp')
import row_duration_scan_lib
from test_residual_scoring import resid
from test_posterior_scan_row0 import posterior_scores
cases=[
(7,543,563,['это','эта','тесты','сша','что','мне']),
(7,596,646,['заявление','гелий','мне','президент','тесты']),
(0,96,131,['назад','глаза','эта','лет','тысячи']),
(0,285,313,['сказал','сказок','сказано','алла','что']),
(0,321,337,['что','уже','к','э','слишком']),
(0,574,592,['солнца','рожь','роль','ан','сказал'])]
pm=pickle.load(open('/tmp/cont-phonephase-posterior-pca32-cw0.pkl','rb'))
rows={}
for sel,a,b,ws in cases:
 if sel not in rows:
  row=row_duration_scan_lib.build_row(sel,['что']);rows[sel]=(row,posterior_scores(row['Z'],pm))
print('case correct_rank correct_residual margins')
wins=0;tot=0
for sel,a,b,ws in cases:
 row,P=rows[sel];vals=[]
 for w in ws:
  try:r,raw,lc,c=resid(row,pm,P,w,a,b);vals.append((r,w,raw,lc))
  except Exception as e:vals.append((999,w,0,0))
 vals.sort();correct=ws[0];rank=[x[1] for x in vals].index(correct)+1;tot+=1;wins+=rank==1
 print(sel,a,b,correct,'rank',rank,[(w,round(float(r),1)) for r,w,raw,lc in vals])
print('correct wins',wins,'/',tot)
