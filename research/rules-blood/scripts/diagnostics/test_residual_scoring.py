import sys,pickle,numpy as np
sys.path.insert(0,'/tmp')
import row_duration_scan_lib,debug_canonical_forced2 as d
from test_canonical_posterior_trie import constrained_free_loop
from test_posterior_scan_row0 import posterior_scores

def loop_for(row,pm,per=3):
 Z=row['Z'];P=posterior_scores(Z,pm)
 # energy weights unused at prior0
 ww=np.zeros(Z.shape[0],dtype=np.float32)
 return constrained_free_loop(P,list(pm['names']),0,ww,per=per,pdurscale=1.0,coef=0.5)[1]

_LCACHE={}
def resid(row,pm,P,w,a,b,per=3):
 raw,fill,margin,counts,phones=d.align_word(row,pm,w,per,a,b,prior=0)
 key=(id(P),int(a),int(b),int(per))
 if key not in _LCACHE:
  ps=P[a:b+1];ww=np.zeros(ps.shape[0],dtype=np.float32)
  _LCACHE[key]=float(constrained_free_loop(ps,list(pm['names']),0,ww,per=per,pdurscale=1.0,coef=0.5)[1][-1])
 lc=_LCACHE[key]
 return raw-lc,raw,lc,counts

def main():
 pm=pickle.load(open('/tmp/cont-phonephase-posterior-pca32-cw0.pkl','rb'))
 row=row_duration_scan_lib.build_row(7,['что']);loop=posterior_scores(row['Z'],pm)
 print('row7 interval residual/raw/loop')
 for w in ['это','тесты','сша','эта']:
  for a,b in [(534,569),(543,569)]:
   try:r,raw,lc,c=resid(row,pm,loop,w,a,b);print(w,a,b,round(float(r),1),round(float(raw),1),round(float(lc),1),c.tolist())
   except Exception as e:print(w,'ERR',e)
 row=row_duration_scan_lib.build_row(0,['что']);loop=posterior_scores(row['Z'],pm)
 print('row0 reference-ish residuals')
 for w,a,b in [('назад',104,132),('сказал',287,317),('сказок',287,317),('что',321,337),('вычислить',90,180)]:
  try:r,raw,lc,c=resid(row,pm,loop,w,a,b);print(w,a,b,round(float(r),1),round(float(raw),1),round(float(lc),1),c.tolist())
  except Exception as e:print(w,'ERR',e)
if __name__=='__main__':main()
