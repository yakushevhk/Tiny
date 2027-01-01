import sys,pickle,numpy as np,os
sys.path.insert(0,'/tmp')
import row_duration_scan_lib
from test_posterior_scan_row0 import posterior_scores
row=row_duration_scan_lib.build_row(7,['что']);pm=pickle.load(open(os.environ.get('POST','/tmp/cont-piecephaseblank-posterior-pca64-cw0-off22exactdur-notrim-logtemp.pkl'),'rb'))
P=posterior_scores(row['Z'],pm);names=list(pm['names']);ix={n:i for i,n in enumerate(names)}
# runtime-matched no-trim absolute TDT piece intervals on validation row7.
segs=[('▁п',218,234),('ре',234,250),('зи',250,266),('д',266,282),('ент',282,298),('▁с',298,314),('ша',330,346),('▁д',346,358),('ж',358,370),('ор',370,382),('д',382,394),('ж',394,402),('▁бу',418,430),('ш',430,446),('▁при',462,478),('вет',494,510),('ство',510,526),('вал',526,542),('▁это',574,590),('▁з',590,606),('ая',606,622),('вл',638,654),('ение',654,670)]
print('classes',len(names),'row',len(P))
for piece,a,b in segs:
 n=max(1,b-a);bounds=np.linspace(a,b,4).round().astype(int);vals=[];tops=[]
 for q in range(3):
  aa,bb=bounds[q],max(bounds[q]+1,bounds[q+1]);lab=piece+'#p'+str(q)
  if lab in ix:
   cost=-P[aa:bb,ix[lab]];vals.append((q,round(float(cost.mean()),2),round(float(cost.max()),2)))
  ii=np.argsort(P[(aa+bb)//2])[-4:][::-1];tops.append([(names[z],round(float(P[(aa+bb)//2,z]),1)) for z in ii])
 print(piece,a,b,'truecost',vals,'midtop',tops)
