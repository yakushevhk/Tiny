import sys,pickle,numpy as np
sys.path.insert(0,'/tmp')
import row_duration_scan_lib,debug_canonical_forced2 as d,probe_boundback_scan as pb,explicit_russian_g2p as rg2p
from test_posterior_scan_row0 import posterior_scores
import loop_weighted_phonot_lib as wpl
pm=pickle.load(open('/tmp/cont-exactback-posterior-pca32-cw0-off22durfix-min50.pkl','rb'))
def pron(w):return [str(x).casefold() for x in (pb.g['entries'].get(w) or pb.g.get('allentries',{}).get(w) or rg2p.variants(w)[0])]
def sc(row,P,w,a,b,extleft=None,extright=None):
 raw,c,ph,u=d.align_word_precomputed_exact(row,pm,P,w,3,a,b,extleft=extleft,extright=extright)
 return float(raw+0.5*wpl.word_phono_cost(wpl.pron(w))),u
cases=[
 (0,'назад',96,131,['назад','глаза','тысячи'],'t̪','tɕ'),
 (0,'что',321,337,['что','уже'],'ɫ','s̪'),
 (7,'заявление',596,646,['заявление','президент','гелий'],'ə',None),
 (7,'это',543,563,['это','эта','сша','тесты'],'ɫ','z̪'),
]
cache={}
for sel,cw,a,b,words,lctx,rctx in cases:
 if sel not in cache:
  row=row_duration_scan_lib.build_row(sel,['что']);cache[sel]=(row,posterior_scores(row['Z'],pm))
 row,P=cache[sel]
 print('\ncase',cw,'context',lctx,rctx)
 vals=[]
 for w in words:
  v,u=sc(row,P,w,a,b,extleft=lctx,extright=rctx)
  vals.append((w,round(v,1)))
 print('oracle-context',sorted(vals,key=lambda x:x[1]))
 v,u=sc(row,P,cw,a,b,extleft=lctx,extright=rctx)
 print('correct units firstlast',u[:3],u[-3:])
