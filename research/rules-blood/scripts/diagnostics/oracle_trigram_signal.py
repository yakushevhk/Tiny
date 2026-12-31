import sys,json,pickle,os,collections,numpy as np
sys.path.insert(0,'/tmp');sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
os.environ['TRIMREL']='1e-9'
exec(open('/tmp/eval_sparse_beam_grid.py').read().split('lm=dict(')[0])
ng=pickle.load(open('/tmp/ruwiki-ngrams-10g.pkl','rb'));tri=ng['tri'];bi=ng['bi'];uni=ng['uni']
targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
rows=[json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl') if json.loads(x)['split']=='validation']
tr={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
meta=pickle.load(open('/tmp/beammeta-asc01lowidx.pkl','rb'))
# row order same selection first 16 pos rows
sel=[]
for rr in rows:
 rr_refs=[x for x in target_intervals(rr,tr[rr['id']],0) if x[0] in targets]
 if rr_refs:sel.append(rr)
 if len(sel)>=16:break
print('rows',len(sel))
stats=collections.Counter();examples=[]
for ii,r in enumerate(sel):
 try:cand=pickle.load(open(f'/tmp/lattice-ascfinal-{ii}.pkl','rb'))
 except:continue
 refs=target_intervals(r,tr[r['id']],feat_ta(r)[1])
 words=[x[0] for x in refs]
 for k,(rw,ra,rb) in enumerate(refs):
  if rw not in targets:continue
  # scan target candidates overlapping ref
  ov=[]
  for z in cand:
   if z['word'] not in targets or z['word']==rw:continue
   inter=max(0,min(rb,z['finish'])-max(ra,z['start'])+1)
   frac=inter/max(1,min(rb-ra+1,z['finish']-z['start']+1))
   if frac>=0.3:ov.append((z['score'],frac,z['word']))
  if not ov:continue
  comp=max(ov)[2]
  p2=words[k-2] if k>=2 else '<bos2>';p1=words[k-1] if k>=1 else '<bos>';nw=words[k+1] if k+1<len(words) else '<eos>'
  ct=tri.get((p2,p1,rw),0);cf=tri.get((p2,p1,comp),0)
  ct2=tri.get((p1,rw,nw),0);cf2=tri.get((p1,comp,nw),0)
  # smoothed simple score combining left/right exact trigram presence; raw counts diagnostic
  key='bothcorrect' if ct+cf+ct2+cf2 and ct+ct2>cf+cf2 else 'bothfalse' if ct+cf+ct2+cf2 and ct+ct2<cf+cf2 else 'tiezero' if ct+cf+ct2+cf2==0 else 'tie'
  stats[key]+=1
  examples.append((key,ii,rw,comp,p2,p1,nw,ct,cf,ct2,cf2,ov[:3]))
print('stats',stats,'n',sum(stats.values()))
for x in examples[:50]:print(x)
