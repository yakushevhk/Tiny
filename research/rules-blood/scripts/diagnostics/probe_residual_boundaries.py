import sys,pickle,numpy as np,time
sys.path.insert(0,'/tmp')
import row_duration_scan_lib
from test_residual_scoring import resid
from test_posterior_scan_row0 import posterior_scores
pm=pickle.load(open('/tmp/cont-phonephase-posterior-pca32-cw0.pkl','rb'))
for sel,cases in [(7,[('это',535,569),('заявление',588,645)]),(0,[('назад',91,132),('сказал',285,316),('что',321,337),('солнца',574,593)])]:
 row=row_duration_scan_lib.build_row(sel,['что']);P=posterior_scores(row['Z'],pm)
 print('SEL',sel)
 for w,a0,b0 in cases:
  vals=[]
  # local boundary refinement around lattice seed; length free but nonzero
  for a in range(a0-8,a0+9):
   for b in range(b0-8,b0+9):
    if b-a+1<5:continue
    try:r,raw,lc,c=resid(row,pm,P,w,a,b);vals.append((r,a,b,raw,lc))
    except Exception:pass
  vals.sort()
  print(w,'seed',a0,b0,'best',[(round(float(r),1),a,b) for r,a,b,raw,lc in vals[:8]],'seedres',next((round(float(r),1) for r,a,b,raw,lc in vals if a==a0 and b==b0),None))
