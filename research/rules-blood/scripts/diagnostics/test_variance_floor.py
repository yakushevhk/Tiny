import sys,os,numpy as np,pickle
sys.path.insert(0,'/tmp');os.environ.setdefault('BOUNDBACK','1');os.environ.setdefault('FORCEBACKOFF','exact')
import row_duration_scan_lib
import probe_boundback_scan as pb
from row_duration_scan_lib import build_row,word_scan_inputs
from fixed_align_compare import fixed_align
model=pb.g['model'];pmf=pb.g['pmf']
def setvar(mode):
 if mode=='current':var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1
 elif mode=='raw':var=np.maximum(model['var'],1e-5)
 elif mode=='floor03':var=np.maximum(model['var']*0.75-0.03,1e-5)+0.03
 elif mode=='floor01':var=np.maximum(model['var']*0.75-0.03,1e-5)+0.01
 elif mode=='scale05':var=np.maximum(model['var']*0.5,1e-5)+0.03
 pb.g['a']=(model['mu'].astype(np.float32),(1/var).astype(np.float32),np.log(var).astype(np.float32),model['weights'].astype(np.float32),pmf['mu'].astype(np.float32),(1/np.maximum(pmf['var'],1e-5)).astype(np.float32),np.log(np.maximum(pmf['var'],1e-5)).astype(np.float32),pmf['weights'].astype(np.float32))
words=['тысячи','мили','что','подходы','солнца','мандата','вокруг']
intervals=[('ref','тысячи',27,75),('event','мили',50,93),('ref','что',331,347),('ref','солнца',555,619)]
for mode in ['current','floor03','floor01','raw','scale05']:
 setvar(mode)
 row=build_row(0,words)
 print('\nMODE',mode)
 for label,ww,s,e in intervals:
  vals=[]
  for q in ['тысячи','мили','что','подходы','солнца','мандата','вокруг']:
   cc,seq,pp,ff,dm=word_scan_inputs(row,q);sc,bc,fc=fixed_align(cc,seq,pp,ff,dm,s,e);vals.append((sc,q))
  print(label,ww,s,e,sorted([(round(float(a),2),q) for a,q in vals],reverse=True))
