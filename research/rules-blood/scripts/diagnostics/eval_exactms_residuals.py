import sys,pickle,numpy as np
sys.path.insert(0,'/tmp')
import row_duration_scan_lib,debug_canonical_forced2 as d
LMV=list(np.load('/tmp/ruwiki-sparse-lm-fixed-top20000-alpha3.npz',allow_pickle=True)['vocab'])
from test_residual_scoring import resid
from test_posterior_scan_row0 import posterior_scores

def main():
 pm=pickle.load(open('/tmp/cont-phonephase-posterior-pca32-cw0.pkl','rb'))
 for sel in [0,7]:
  art=pickle.load(open(f'/tmp/canonpost-{sel}-k2-prior2.0-wip5-pdur1.0-hy0-hd0-rb1xms2-ct.pkl','rb'))
  row=row_duration_scan_lib.build_row(sel,['что']);loop=posterior_scores(row['Z'],pm)
  print('ROW',sel)
  for xx,a,b in art['events']:
   w=LMV[int(xx)] if isinstance(xx,(int,np.integer)) or (isinstance(xx,str) and xx.isdigit()) else xx
   try:
    r,raw,lc,c=resid(row,pm,loop,w,a,b,per=3);print(w,a,b,'res',round(float(r),1),'perframe',round(float(r/max(1,b-a+1)),2),'len',b-a+1)
   except Exception as e:print(w,a,b,'ERR',e)
if __name__=='__main__':main()
