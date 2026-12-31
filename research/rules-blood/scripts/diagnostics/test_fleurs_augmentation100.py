# Validation-only FLEURS continuous-speech augmentation experiment.
# Offline teacher forced alignments locate target-word spans; runtime rules remain explicit acoustic templates.
import sys,json,glob,wave,numpy as np,time,collections,os
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
import build_msw_speech_rules as SM
import build_msw_causal_speech_rules as C
from build_rule_artifacts import dba,readwav
import importlib.util
spec=importlib.util.spec_from_file_location('HB','/home/ubuntu/repos/Tiny/research/rules-blood/scripts/build_hybrid_msw100_variance_rules.py');HB=importlib.util.module_from_spec(spec);spec.loader.exec_module(HB)
t0=time.time();rows=SM.load_rows('/home/ubuntu/repos/Tiny/research/rules-blood/data/msw-ru-100-train80-manifest.jsonl');words=set(x['label'] for x in rows)
outdir='/tmp/fleurs-word-spans';os.makedirs(outdir,exist_ok=True)
spanrows=[];meta=[]
for p in sorted(glob.glob('/tmp/tiny-fleurs-teacher-traces/beam1/train/*.final.json')):
 x=json.load(open(p));ev=[e for e in x['forced_events'] if not e.get('blank')]
 groups=[]
 for e in ev:
  if e['piece'].startswith('▁') or not groups:groups.append([])
  groups[-1].append(e)
 wav=readwav(x['wav'])
 for gi,g in enumerate(groups):
  text=''.join(z['piece'].replace('▁','') for z in g).casefold()
  if text not in words:continue
  sf=groups[gi-1][-1]['frame'] if gi else max(0,g[0]['frame']-6);ef=g[-1]['frame']
  # Encoder output is 25 Hz; emission frames are token-completion boundaries.
  # Use a symmetric 40 ms contextual pad but exclude impossible/inverted spans.
  a=max(0,sf*640-640);b=min(len(wav),ef*640+640)
  if b-a<int(0.12*16000) or b-a>int(1.4*16000):continue
  rid=f"{x['id']}-{gi}-{text}";path=f'{outdir}/{rid}.wav';y=wav[a:b]
  with wave.open(path,'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes((np.clip(y,-1,1)*32767).astype('<i2').tobytes())
  spanrows.append({'id':rid,'label':text,'path':path,'split':'train','speaker_id':x['id'].split('-')[-1]})
  meta.append({'id':rid,'label':text,'source':x['id'],'start_encoder_frame':sf,'end_encoder_frame':ef,'duration_ms':(b-a)/16})
print('extracted',len(spanrows),'words',len(set(x['label'] for x in spanrows)),'sec',time.time()-t0,flush=True)
mean,scales=C.pooled_stats(rows)
msw_feats=[HB.speech_feature(x,mean,scales,.05) for x in rows]
fl_feats=[HB.speech_feature(x,mean,scales,.05) for x in spanrows]
validx=[i for i,x in enumerate(rows) if x['split']=='validation'];true=[rows[i]['label'] for i in validx];labs=sorted(set(x['label'] for x in rows));X,Xl=HB.packfixed([msw_feats[i] for i in validx],120)
zt=np.load('/tmp/msw100-teacher-var-validation.npz',allow_pickle=True);St=zt['S']
def evalset(templates,vars,name):
 T,Tl=HB.packfixed([x['frames'] for x in templates],140);V,_=HB.packfixed(vars,140);tlabs=[x['label'] for x in templates];Sall=HB.eval_weighted(X,Xl,T,Tl,V,.3,8)
 S=np.full((len(validx),len(labs)),1e100)
 for j,lab in enumerate(tlabs):li=labs.index(lab);S[:,li]=np.minimum(S[:,li],Sall[:,j])
 pred=np.argmin(S,1);acc=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);top5=sum(true[i] in [labs[x] for x in np.argsort(S[i])[:5]] for i in range(len(true)))/len(true)
 res=[]
 for w in [.2,.25,.3,.35]:
  Zs=(S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9);Zt=(St-St.mean(1,keepdims=True))/(St.std(1,keepdims=True)+1e-9);Z=(1-w)*Zs+w*Zt
  pred=np.argmin(Z,1);acc2=sum(true[i]==labs[j] for i,j in enumerate(pred))/len(true);res.append((acc2,w))
 print(name,'templates',len(templates),'acc',acc,'top5',top5,'combo',sorted(res,reverse=True)[:2],'sec',time.time()-t0,flush=True)
 return S
# baseline one MSW centroid
base_templates=[];base_vars=[]
byfl=collections.defaultdict(list)
for i,x in enumerate(spanrows):byfl[x['label']].append(i)
for lab in labs:
 ids=[i for i,x in enumerate(rows) if x['split']=='train' and x['label']==lab];cen=dba([msw_feats[i] for i in ids],iters=4);base_templates.append({'label':lab,'frames':cen});base_vars.append(HB.template_variance(msw_feats,ids,cen))
evalset(base_templates,base_vars,'msw-base')
# add separate continuous prototype where >=3 spans, capped at 30 per word deterministic spread
for minn in [2,4]:
 templates=list(base_templates);vars=list(base_vars);usedwords=0;usedrows=0
 for lab in labs:
  ids=byfl.get(lab,[])
  if len(ids)<minn:continue
  if len(ids)>30:ids=[ids[round(z*(len(ids)-1)/29)] for z in range(30)]
  cen=dba([fl_feats[i] for i in ids],iters=4);templates.append({'label':lab,'frames':cen});vars.append(HB.template_variance(fl_feats,ids,cen));usedwords+=1;usedrows+=len(ids)
 print('augment config min',minn,'words',usedwords,'rows',usedrows,flush=True)
 evalset(templates,vars,'msw+fleurs-min'+str(minn))
json.dump(meta,open('/tmp/fleurs-word-span-provenance.json','w'),ensure_ascii=False,indent=2)
