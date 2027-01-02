# Position-aware continuous keyword evaluation against offline teacher forced-alignment intervals.
# Teacher positions are noisy supervision, but they expose whether a score actually fires near the target.
import sys,json,re
from pathlib import Path
import numpy as np
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from build_fleurs_phone_rules import piece_groups
import build_teacher_rules as B
from build_rule_artifacts import readwav
from sklearn.metrics import roc_auc_score


from msc_features import frames_from_pcm,cmvn,CEP

def speech_segment_robust(feat,rel=0.02,pad=6,min_frames=4,q=0.98):
 if len(feat)==0:return feat,0,0
 e=feat[:,CEP];ref=float(np.quantile(e,q));ids=np.where(e>=ref+np.log(rel))[0]
 if len(ids)==0:return feat,0,len(feat)
 a=max(0,int(ids[0])-pad);b=min(len(feat),int(ids[-1])+pad+1)
 if b-a<min_frames:
  c=(a+b)//2;a=max(0,c-min_frames//2);b=min(len(feat),a+min_frames)
 return feat[a:b],a,b

def uv_detail_robust(x):
 raw=frames_from_pcm(x);tr,a,b=speech_segment_robust(raw)
 z=cmvn(tr)[:,:CEP];sd=z.std(axis=0)+1e-6;base=z/sd
 w=np.array([1.0]*5+[0.55]*8);cep=base[:,:13]*w
 e=tr[:,CEP].astype(float);zc=tr[:,CEP+1].astype(float)
 e=(e-e.mean())/(e.std()+1e-6);zc=(zc-zc.mean())/(zc.std()+1e-6)
 return np.concatenate([cep,(0.5*e)[:,None],(0.5*zc)[:,None]],axis=1),a,b

def intervals_for(row,trace):
 x=json.load(open(trace['prefix']+'.final.json'));ev=[z for z in x.get('forced_events',[]) if not z.get('blank')];pieces=[z.get('piece','') for z in ev];groups=piece_groups(pieces);words=trace['normalized_text'].split()
 base,ta,tb=uv_detail_robust(readwav(row['path']))
 segs=[];prev=0
 for e in ev:
  end=int(e['frame'])+1;segs.append((prev,end));prev=end
 out={}
 for wi,(ga,gb) in enumerate(groups):
  if wi>=len(words):break
  w=words[wi];ea=segs[ga][0];eb=segs[gb-1][1]
  fa=max(0,int(round(ea*4-22-ta)));fb=max(fa+1,int(round(eb*4-22-ta)))
  out.setdefault(w,[]).append((fa,fb))
 return out

def main(fn):
 z=np.load(fn,allow_pickle=True);Ic=z['Ic'];labs=[str(x) for x in z['labs']];lex=set(labs)
 rows=[]
 for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl'):
  r=json.loads(x)
  if r['split']=='validation':rows.append(r)
 traces={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
 labels=[];scores=[];entries=[]
 for i,r in enumerate(rows):
  inter=intervals_for(r,traces[r['id']])
  for j,w in enumerate(labs):
   raw,cnt,first,last=Ic[i,j]
   if last<first:last=first+max(cnt-1,0)
   ov=0.0
   for a,b in inter.get(w,[]):
    inter_len=max(0,min(last,b)-max(first,a)+1)
    ov=max(ov,inter_len/max(1,min(b-a+1,last-first+1)))
   hit=bool(inter.get(w))
   entries.append({'row':i,'id':r['id'],'word':w,'hit':hit,'overlap':ov,'raw':raw,'cnt':cnt,'first':first,'last':last,'truth':inter.get(w,[])})
 for ovthr in [0.1,0.25,0.5]:
  y=np.array([e['hit'] and e['overlap']>=ovthr for e in entries])
  for norm in ['raw','pf']:
   sc=np.array([e['raw'] if norm=='raw' else e['raw']/max(e['cnt'],1) for e in entries])
   print(fn,'overlap',ovthr,norm,'localized positives',int(y.sum()),'auc',roc_auc_score(y,sc),'posmed',np.median(sc[y]),'negmed',np.median(sc[~y]))
  # best localized hit competition: winning label must overlap its true interval.
  good=[];bad=[]
  for i in range(len(rows)):
   es=[e for e in entries if e['row']==i]
   if not any(e['hit'] for e in es):continue
   best=max(es,key=lambda e:e['raw']/max(e['cnt'],1))
   (good if best['hit'] and best['overlap']>=ovthr else bad).append(best)
  print(' best-localized',len(good),'/',len(good)+len(bad),'=',len(good)/max(1,len(good)+len(bad)))
 # Examples of strongest correct-text but misaligned scores.
 mis=[e for e in entries if e['hit'] and e['overlap']<0.1]
 mis.sort(key=lambda e:e['raw']/max(e['cnt'],1),reverse=True)
 print('top misaligned correct-text scores')
 for e in mis[:8]:print(e['id'],e['word'],'pf',round(e['raw']/max(e['cnt'],1),1),'pred',e['first'],e['last'],'truth',e['truth'])
if __name__=='__main__':
 import sys
 main(sys.argv[1])
