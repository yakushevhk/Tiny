import pickle,numpy as np,sys
speech_path=sys.argv[1] if len(sys.argv)>1 else '/tmp/fleurs-scaled-allspeech-filler-gmm16.pkl'
edge_path=sys.argv[2] if len(sys.argv)>2 else '/tmp/fleurs-edge-filler-kmeans4.pkl'
sp=pickle.load(open(speech_path,'rb'));ed=pickle.load(open(edge_path,'rb'))
for aw in [0.2,0.35,0.5]:
 mu=np.concatenate([sp['means'],ed['means']],axis=0).astype(np.float32)
 var=np.concatenate([sp['variances'],ed['variances']],axis=0).astype(np.float32)
 lw=np.concatenate([sp['log_weights']+np.log(1-aw),ed['log_weights']+np.log(aw)],axis=0).astype(np.float32)
 out={'format':'tiny-explicit-merged-edge-speech-filler-v1','components':len(lw),'dims':mu.shape[1],'means':mu,'variances':var,'log_weights':lw,'edge_weight':aw,'speech_source':speech_path,'edge_source':edge_path,'license':'CC-BY-4.0 FLEURS upstream train only'}
 fn=f'/tmp/fleurs-merged-edge{int(aw*100)}-speech-filler.pkl';pickle.dump(out,open(fn,'wb'));print(fn)
