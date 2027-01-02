# Flatten corrected continuous phone/phase backoff plus low-energy filler into one explicit GMM.
import pickle,numpy as np,json
pp='/tmp/fleurs-phone-backoff-robusttrim14-mix16.pkl';lp='/tmp/fleurs-lowenergy-filler-kmeans16-adapttrain.pkl'
pm=pickle.load(open(pp,'rb'));lm=pickle.load(open(lp,'rb'));aw=0.35
mu=[];var=[];lw=[]
ns=len(pm['names'])
for i in range(ns):
 mu.append(pm['mu'][i]);var.append(pm['var'][i]);lw.append(pm['weights'][i]+np.log((1-aw)/ns))
mu.append(lm['means']);var.append(lm['variances']);lw.append(lm['log_weights']+np.log(aw))
mu=np.concatenate(mu,axis=0).astype(np.float32);var=np.concatenate(var,axis=0).astype(np.float32);lw=np.concatenate(lw,axis=0).astype(np.float32)
out={'format':'tiny-explicit-phonebackoff-robust14-low35-filler-v1','components':len(lw),'dims':mu.shape[1],'means':mu,'variances':var,'log_weights':lw,'license':'CC-BY-4.0 FLEURS upstream train only','provenance':'flattened robusttrim14 phone/phase backoff plus low-energy filler; offline-derived explicit parameters'}
path='/tmp/fleurs-phonebackoff-robust14-low35-filler.pkl';pickle.dump(out,open(path,'wb'));print(json.dumps({'out':path,'components':len(lw),'phone_states':ns}))
