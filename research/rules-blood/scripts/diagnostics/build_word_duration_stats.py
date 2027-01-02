# Teacher-forced word duration statistics in 100 Hz frontend frames.
# Durations are explicit discrete evidence, not neural runtime dependencies.
import json,collections,pickle,sys
import numpy as np
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from build_fleurs_phone_rules import piece_groups
adapt=set(json.loads(x)['id'] for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-upstream-adapttrain-manifest.jsonl'))
D=collections.defaultdict(list);used=rows=0
for line in open('/tmp/tiny-fleurs-teacher-traces-upstream/beam1/fulltrain/index.jsonl'):
 r=json.loads(line)
 if r['id'] not in adapt:continue
 rows+=1
 try:x=json.load(open(r['prefix']+'.final.json'))
 except:continue
 ev=[z for z in x.get('forced_events',[]) if not z.get('blank')];pieces=[z.get('piece','') for z in ev]
 if not ev:continue
 groups=piece_groups(pieces);words=r['normalized_text'].split();segs=[];prev=0
 for e in ev:segs.append((prev,int(e['frame'])+1));prev=int(e['frame'])+1
 for wi,(ga,gb) in enumerate(groups):
  if wi>=len(words) or ga>=len(segs) or gb-1>=len(segs):continue
  dur=(segs[gb-1][1]-segs[ga][0])*4
  if dur>0:D[words[wi]].append(float(dur));used+=1
stats={}
for w,x in D.items():
 a=np.array(x);stats[w]={'n':len(x),'mean':float(a.mean()),'std':float(a.std()+8.0),'median':float(np.median(a)),'q10':float(np.quantile(a,.1)),'q90':float(np.quantile(a,.9))}
out={'format':'fleurs-word-duration-stats-v1','rows':rows,'entries':used,'stats':stats,'provenance':'teacher forced-alignment intervals on adapttrain speaker subset; converted 25 Hz encoder spans to 100 Hz frontend frames by x4'}
pickle.dump(out,open('/tmp/fleurs-word-duration-stats-adapttrain.pkl','wb'))
print('rows',rows,'entries',used,'words',len(stats),'mean dur',np.mean([v['mean'] for v in stats.values()]))
