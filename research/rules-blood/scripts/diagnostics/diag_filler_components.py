# Oracle sanity check: strict target cost vs filler on teacher reference intervals.
import sys,json,numpy as np,pickle
sys.path.insert(0,'/tmp');sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import anti_lexicon_lib as AL
from msc_features import frames_from_pcm,cmvn,CEP
from build_rule_artifacts import readwav
import build_teacher_rules as B
from test_neighbor_oracle_competition import intervals

def speech_segment_robust(feat,rel=0.02,pad=6,min_frames=4,q=0.98):
 if len(feat)==0:return feat,0,0
 e=feat[:,CEP];ref=float(np.quantile(e,q));ids=np.where(e>=ref+np.log(rel))[0]
 if len(ids)==0:return feat,0,len(feat)
 a=max(0,int(ids[0])-pad);b=min(len(feat),int(ids[-1])+pad+1)
 if b-a<min_frames:
  c=(a+b)//2;a=max(0,c-min_frames//2);b=min(len(feat),a+min_frames)
 return feat[a:b],a,b

def feat_ta(r):
 raw=frames_from_pcm(readwav(r['path']));tr,ta,tb=speech_segment_robust(raw)
 z=cmvn(tr)[:,:CEP];sd=z.std(axis=0)+1e-6;base=z/sd
 w=np.array([1.0]*5+[0.55]*8);cep=base[:,:13]*w
 e=tr[:,CEP].astype(float);zc=tr[:,CEP+1].astype(float)
 e=(e-e.mean())/(e.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
 base=np.concatenate([cep,(0.5*e)[:,None],(0.5*zc)[:,None]],axis=1)
 pad=np.pad(base,((6,6),(0,0)),mode='edge')
 return np.stack([np.concatenate([pad[i+j] for j in range(13)]) for i in range(len(base))],axis=0).astype(np.float32),ta

def target_intervals(row,trace,ta):
 out=[]
 for w,ea,eb in intervals(row,trace):out.append((w,int(round(ea*4-22-ta)),int(round(eb*4-22-ta))))
 return out
from test_continuous_unigram_beam import filler_frames
from test_boundary_shift_oracle import load_model,make_builder
from build_fleurs_phone_rules import load_entries
model=pickle.load(open('/tmp/triphone-gaussian-robusttrim22-16-adapttrain.pkl','rb'));pmf=pickle.load(open('/tmp/fleurs-phone-backoff-robusttrim22-mix16.pkl','rb'));var=np.maximum(model['var']*0.75-0.03,1e-5)+0.1;a=(model['mu'].astype(np.float32),(1/var).astype(np.float32),np.log(var).astype(np.float32),model['weights'].astype(np.float32),pmf['mu'].astype(np.float32),(1/np.maximum(pmf['var'],1e-5)).astype(np.float32),np.log(np.maximum(pmf['var'],1e-5)).astype(np.float32),pmf['weights'].astype(np.float32));entries=load_entries();buildseq=make_builder(model,pmf,entries,'adaptive')
fm=pickle.load(open('/tmp/fleurs-phonebackoff-robust22-low35-filler.pkl','rb'));fargs=(fm['means'].astype(np.float32),(1/np.maximum(fm['variances'].astype(np.float32),1e-5)).astype(np.float32),np.log(np.maximum(fm['variances'].astype(np.float32),1e-5)).astype(np.float32),fm['log_weights'].astype(np.float32))

# filler component split indices: 232 crossctx phone backoff states * 16 mixtures, then low-energy mixtures
nsplit=243*16
fmu=fm['means'].astype(np.float32);fvar=np.maximum(fm['variances'].astype(np.float32),1e-5);fiv=1/fvar;flog=np.log(fvar);fw=fm['log_weights'].astype(np.float32)
def fillpart(pcarr,lcarr,a,b):
 return float(np.mean(pcarr[a:b])),float(np.mean(lcarr[a:b])),0.0

targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
rows=[json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl') if json.loads(x)['split']=='validation'];tr={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
for r in rows[:10]:
 Z,ta=feat_ta(r);fc=filler_frames(Z,*fargs);pcarr=filler_frames(Z,fmu[:nsplit],fiv[:nsplit],flog[:nsplit],fw[:nsplit]);lcarr=filler_frames(Z,fmu[nsplit:],fiv[nsplit:],flog[nsplit:],fw[nsplit:]);refs=[x for x in target_intervals(r,tr[r['id']],ta) if x[0] in targets]
 if not refs:continue
 print(r['id'],flush=True)
 for w,aa,bb in refs:
  aa=max(0,aa);bb=min(len(Z)-1,bb);Zi=Z[aa:bb+1]
  if len(Zi)<4:continue
  s,t,fb=buildseq(w,len(Zi));tc=AL.strict_cost_mixed(Zi,np.array(s,dtype=np.int64),np.array(t,dtype=np.int64),*a)
  pc,lc,cc=fillpart(pcarr,lcarr,aa,bb+1);cc=float(np.mean(fc[aa:bb+1]));fill=float(np.mean(fc[aa:bb+1]));print(' ',w,aa,bb,'len',len(Zi),'states',len(s),'target',round(tc,2),'filler',round(fill,2),'diff',round(tc-fill,2),'phone',round(pc,2),'low',round(lc,2),'comb',round(cc,2),'tdiff-phone',round(tc-pc,2),'tdiff-low',round(tc-lc,2))
