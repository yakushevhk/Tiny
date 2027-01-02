# Flatten compact robust22 non-target speech and low-energy fillers into one explicit GMM.
import pickle,numpy as np,json
for k in (16,32):
 sp=pickle.load(open(f'/tmp/fleurs-oov-speech-filler-robust22-kmeans{k}.pkl','rb'))
 le=pickle.load(open('/tmp/fleurs-lowenergy-filler-robust22-kmeans16.pkl','rb'))
 speech_weight=0.65
 mu=np.concatenate([sp['means'],le['means']]).astype(np.float32)
 var=np.concatenate([sp['variances'],le['variances']]).astype(np.float32)
 lw=np.concatenate([sp['log_weights']+np.log(speech_weight),le['log_weights']+np.log(1-speech_weight)]).astype(np.float32)
 out={'format':'tiny-explicit-compact-oov-lowenergy-filler-robust22-v2','components':len(lw),'dims':mu.shape[1],'means':mu,'variances':var,'log_weights':lw,'speech_weight':speech_weight,'license':'CC-BY-4.0 FLEURS upstream train only','provenance':'compact kmeans robust22 non-target speech plus robust22 low-energy/non-speech components; offline teacher used only to exclude target intervals'}
 path=f'/tmp/fleurs-compact-oov-low-filler-robust22-v2-k{k}.pkl'
 pickle.dump(out,open(path,'wb'));print(json.dumps({'out':path,'components':len(lw)}))
