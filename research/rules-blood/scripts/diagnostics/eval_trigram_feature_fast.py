import pickle,glob,json,numpy as np,collections
ng=pickle.load(open('/tmp/ruwiki-ngrams-10g.pkl','rb'));tri=ng['tri']
targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
def comp_before(p,z,maxov=12,maxgap=35):
 if p['start']>=z['start']:return False
 ov=max(0,min(p['finish'],z['finish'])-max(p['start'],z['start'])+1);gap=max(0,z['start']-p['finish']-1)
 return ov<=maxov and gap<=maxgap
def choose_left(cand,z,exclude=()):
 arr=[]
 for p in cand:
  if p['word']==z['word'] or p in exclude or not comp_before(p,z):continue
  ov=max(0,min(p['finish'],z['finish'])-max(p['start'],z['start'])+1);gap=max(0,z['start']-p['finish']-1)
  # favor acoustically strong, temporally adjacent predecessors
  arr.append((p['score']-0.25*gap-0.5*ov,p))
 return max(arr,key=lambda q:q[0])[1] if arr else None
def choose_right(cand,z,exclude=()):
 arr=[]
 for p in cand:
  if p['word']==z['word'] or p in exclude or not comp_before(z,p):continue
  ov=max(0,min(z['finish'],p['finish'])-max(z['start'],p['start'])+1);gap=max(0,p['start']-z['finish']-1)
  arr.append((p['score']-0.25*gap-0.5*ov,p))
 return max(arr,key=lambda q:q[0])[1] if arr else None
out=[]
for lp in sorted(glob.glob('/tmp/lattice-ascfinal-[0-9]*.pkl'),key=lambda p:int(p.rsplit('-',1)[1].split('.')[0])):
 ii=int(lp.rsplit('-',1)[1].split('.')[0]);rr=pickle.load(open(lp,'rb'));cand=[q for q in rr if q['score']>=0]
 # dedup same word/rough position to avoid hundreds of variants
 for z in rr:
  if z['word'] not in targets or z['score']<0:continue
  l1=choose_left(cand,z);l2=choose_left(cand,l1,exclude=(l1,)) if l1 else None;r1=choose_right(cand,z)
  q=dict(z);q.update(ii=ii)
  q['l1']=l1['word'] if l1 else '<bos>';q['l2']=l2['word'] if l2 else '<bos2>';q['r1']=r1['word'] if r1 else '<eos>'
  q['ltri']=tri.get((q['l2'],q['l1'],z['word']),0);q['ttri']=tri.get((q['l1'],z['word'],q['r1']),0);q['rtri']=tri.get((z['word'],q['r1'],'<eos>'),0)
  q['ltrigram']=(q['l2'],q['l1'],z['word']);q['trigram']=(q['l1'],z['word'],q['r1'])
  out.append(q)
pickle.dump(out,open('/tmp/trifeature-fast.pkl','wb'))
print('n',len(out),'good',sum(z['good'] for z in out))
for th in [1,2,4,10]:
 for key in ['ltri','ttri']:
  print(key,th,'good',sum(z['good'] and z[key]>=th for z in out),'badpos',sum((not z['good']) and z['ii']<78 and z[key]>=th for z in out),'neg',sum(z['ii']>=78 and z[key]>=th for z in out))
print('good examples')
for z in sorted([z for z in out if z['good']],key=lambda q:-q['ttri'])[:40]:print({k:z[k] for k in ['ii','word','start','finish','score','ltri','ttri','trigram','ltrigram']})
print('neg examples')
for z in sorted([z for z in out if z['ii']>=78],key=lambda q:-q['ttri'])[:20]:print({k:z[k] for k in ['ii','word','start','finish','score','ltri','ttri','trigram','ltrigram']})
