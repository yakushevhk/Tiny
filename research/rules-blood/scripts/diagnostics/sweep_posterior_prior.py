exec(open('/tmp/test_posterior_scan_row0.py').read().split("def main():")[0])
from scan_duration_constrained_lib import scan_window_duration
import pickle,os
model=pickle.load(open(os.environ.get('POST','/tmp/cont-phone-posterior-pca32.pkl'),'rb'))
cases={
0:[('тысячи',27,75,'мили'),('солнечная',347,407,'вычислить'),('вокруг',499,555,'мандат'),('солнца',555,619,'прибытии')],
1:[('сезоне',266,330,'более'),('было',330,346,'был'),('было',330,346,'была'),('сообщено',346,398,'сообщил'),('сообщено',346,398,'сообщены')],
7:[('буш',406,434,'больше'),('это',562,578,'этот'),('заявление',578,658,'этот')],
}
for prior in [float(x) for x in os.environ.get('PRIORS','0.5,1,1.5,2,2.5').split(',')]:
 allres=[];details=[]
 for sp,cs in cases.items():
  words=sorted(set([x[0] for x in cs]+[x[3] for x in cs]));row=build_row(sp,words)
  P=posterior_scores(row['Z'],model);fb=(-P.max(axis=1)).astype(np.float32)
  for corr,a,b,false in cs:
   vals=[]
   for w in [corr,false]:
    if w not in row['st']['cand']:vals.append((w,None,None));continue
    cost,seq,pp,ff,dm=word_scan_inputs(row,w);pc=posterior_cost_for(row,w,model,1.0)-prior
    dmin=max(8,int((b-a)*.35));dmax=int((b-a)*1.8)+20;s0=max(0,a-12);s1=min(len(fb)-dmin-1,a+12)
    ps,psx,pex=scan_window_duration(pc,seq,pp,fb,dm,s0,s1,dmin,dmax)
    vals.append((w,round(float(ps),1),(psx,pex)))
   if vals[0][1] is not None and vals[1][1] is not None:
    allres.append(vals[0][1]-vals[1][1]);details.append((sp,corr,false,vals))
 print('prior',prior,'wins',sum(d>0 for d in allres),'/',len(allres),'mean',round(sum(allres)/len(allres),2),'min',round(min(allres),1))
 for x in details:print(' ',x)
