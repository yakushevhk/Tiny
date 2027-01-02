# Row-level continuous keyword/filler threshold metrics using corrected teacher-to-DSP mapping.
import sys,json
import numpy as np
sys.path.insert(0,'/tmp')
from analyze_spotting_positions_robust22 import intervals_for
fn=sys.argv[1] if len(sys.argv)>1 else '/tmp/msw100-keyword-filler-backtrace-hiddenflux22-phonefill-validation.npz'
z=np.load(fn,allow_pickle=True);Ic=z['Ic'];labs=[str(x) for x in z['labs']]
rows=[]
for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl'):
 r=json.loads(x)
 if r['split']=='validation':rows.append(r)
traces={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
entries=[]
for i,r in enumerate(rows):
 inter=intervals_for(r,traces[r['id']])
 for j,w in enumerate(labs):
  raw,cnt,first,last=Ic[i,j]
  if last<first:last=first+max(cnt-1,0)
  ov=0.0
  for a,b in inter.get(w,[]):
   il=max(0,min(last,b)-max(first,a)+1);ov=max(ov,il/max(1,min(b-a+1,last-first+1)))
  entries.append(dict(row=i,word=w,present=bool(inter.get(w)),overlap=ov,pf=raw/max(cnt,1),raw=raw,cnt=cnt))
print('rows',len(rows),'entries',len(entries))
for th in [-20,-15,-10,-8,-6,-5,-4,-3,-2,-1,0,1,2,4,6,8,10,15,20]:
 posrows=set();frows=set();anyrows=set();locpos=0;locfire=0
 for e in entries:
  if e['pf']<=th:continue
  anyrows.add(e['row'])
  if e['present'] and e['overlap']>=.25:
   posrows.add(e['row']);locpos+=1
  else:frows.add(e['row'])
 print('th',th,'correct-hit rows',len(posrows),'rows with any nonlocalized/false fire',len(frows),'anyfire rows',len(anyrows),'localized word hits',locpos)
# oracle target rows denominator
pos=set()
for e in entries:
 if e['present']:pos.add(e['row'])
print('rows containing >=1 lexicon target',len(pos),'target-free',len(rows)-len(pos))
