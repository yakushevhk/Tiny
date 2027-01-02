import sys,os,pickle,numpy as np
sys.path.insert(0,'/tmp');os.environ.setdefault('BOUNDBACK','1')
from row_duration_scan_lib import build_row,word_scan_inputs
from scan_duration_constrained_lib import scan_from_start
from scanword_duration_explicit_lib import robust_duration_cost_matrix
import probe_boundback_scan as pb

def posterior_scores(Z,model):
 X=model['scaler'].transform(Z.astype(np.float32));X=model['input_pca'].transform(X);Q=model['poly'].transform(X).astype(np.float64);Q=np.concatenate([Q,np.ones((len(Q),1))],axis=1)
 return (((Q@model['coef'])-model['mean'])/model['std']).astype(np.float32)

def posterior_cost_for(row,w,model,scale=1.0):
 st=row['st'];cand=st['cand'];lex=st['lex'];ids=np.where(lex['wid']==cand.index(w))[0].astype(np.int64)
 P=posterior_scores(row['Z'],model);pi={p:i for i,p in enumerate(model['names'])}
 out=np.zeros((len(row['Z']),len(ids)),dtype=np.float32)
 for j,si in enumerate(ids):
  nm=pb.g['model']['names'][int(lex['cls'][si])];base=nm.rsplit('#p',1)[0];parts=base.split('|');ph=parts[1].casefold() if len(parts)==3 else None
  if ph in pi:out[:,j]=(-P[:,pi[ph]]*scale).astype(np.float32)
  else:out[:,j]=20
 return out

def main():
 row=build_row(0,['солнца']);model=pickle.load(open(os.environ.get('POST','/tmp/cont-phone-posterior-pca32.pkl'),'rb'))
 cost,seq,pp,ff,dm=word_scan_inputs(row,'солнца')
 for scale in [0.1,0.2,0.5,1.0]:
  pc=posterior_cost_for(row,'солнца',model,scale)
  print('scale',scale)
  for s in [540,550,555,565,586]:
   sc,e=scan_from_start(pc,seq,pp,ff,dm,s,20,100)
   print(' start',s,round(float(sc),2),e,'len',e-s+1)
 print('frame posterior top')
 P=posterior_scores(row['Z'],model);names=model['names']
 for t in [550,555,560,565,570,575,580,585,590,595,600,605,610]:
  ii=np.argsort(P[t])[-5:][::-1];print(t,[(names[i],round(float(P[t,i]),2)) for i in ii], 'fill',round(float(ff[t]),2))
if __name__=='__main__':main()
