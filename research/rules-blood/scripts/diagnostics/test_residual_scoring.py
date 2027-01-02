import sys,pickle,numpy as np,os
sys.path.insert(0,'/tmp')
import row_duration_scan_lib,debug_canonical_forced2 as d
from test_canonical_posterior_trie import constrained_free_loop
import loop_weighted_phonot_lib as wpl
from exact_context_utils import center_marginal
from test_posterior_scan_row0 import posterior_scores

def loop_for(row,pm,per=3):
 Z=row['Z'];P=posterior_scores(Z,pm)
 # energy weights unused at prior0
 ww=np.zeros(Z.shape[0],dtype=np.float32)
 return constrained_free_loop(P,list(pm['names']),0,ww,per=per,pdurscale=1.0,coef=0.5)[1]

_LCACHE={}
_MCACHE={}
def resid(row,pm,P,w,a,b,per=3):
 exact=any('|' in str(n) for n in pm['names'])
 if exact:
  os.environ.setdefault('CTXBETA','0.25');os.environ.setdefault('EDGEEXACT','0')
  raw,counts,phones,units=d.align_word_precomputed_exact(row,pm,P,w,per,a,b)
  mkey=(id(P),id(pm),P.shape)
  if mkey not in _MCACHE:_MCACHE[mkey]=center_marginal(P,list(pm['names']))
  Ploop,loopnames=_MCACHE[mkey]
 else:
  raw,counts,phones=d.align_word_precomputed(row,pm,P,w,per,a,b)
  Ploop=P;loopnames=list(pm['names'])
 trs=float(os.environ.get('TRSCALE','0.5'))
 key=(id(P),int(a),int(b),int(per),trs,exact)
 if key not in _LCACHE:
  ps=Ploop[a:b+1]
  # The normalization path is not an unconstrained best-phone sequence: it
  # pays the same explicit duration and corpus-derived phone-transition costs
  # as lexical hypotheses. Exact-context posteriors are first marginalized to
  # center phone/phase units so normalization is not penalized merely for
  # having a finer contextual label inventory.
  _LCACHE[key]=float(wpl.loopcost2(ps,loopnames,per=per,pdurscale=1.0,coef=0.5,trscale=trs))
 lc=_LCACHE[key]
 raw=raw+trs*wpl.word_phono_cost(wpl.pron(w))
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
