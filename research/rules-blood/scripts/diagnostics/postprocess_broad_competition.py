# Evaluate broad antiword competition in verifier scan candidates.
import pickle,glob,json,os,collections
TAG=os.environ.get('OUTTAG','broad20test')
targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
def ov(a,b,c,d):return max(0,min(b,d)-max(a,c)+1)/max(1,min(b-a+1,d-c+1))
rows=[]
for p in sorted(glob.glob(f'/tmp/lattice-{TAG}-[0-9]*.pkl')):
 ii=int(p.rsplit('-',1)[1].split('.')[0])
 rr=pickle.load(open(p,'rb'))
 # competitive margin: best overlapping non-command scan. Low/negative margin means
 # another broad explanation is stronger even if the command itself is positive.
 for z in rr:
  z['ii']=ii
  if z['word'] in targets:
   comp=[q for q in rr if q['word'] not in targets and ov(z['start'],z['finish'],q['start'],q['finish'])>=0.15]
   z['anti']=max(comp,key=lambda q:q['score'],default=None)
   z['antiscore']=z['anti']['score'] if z['anti'] else -999.0
   z['margin']=z['score']-z['antiscore']
   rows.append(z)
print('target candidates',len(rows),'strictgood',sum(z['good'] for z in rows))
for th in [0,5,10,15,20]:
 for mar in [-20,-10,0,10,20]:
  acc=[z for z in rows if z['score']>=th and z['margin']>=mar]
  print('cfg th',th,'mar',mar,'n',len(acc),'tpfp',sum(z['good'] for z in acc),sum(not z['good'] for z in acc))
print('good examples')
for z in sorted([z for z in rows if z['good']],key=lambda q:-q['margin'])[:15]:print(z['ii'],z['word'],round(z['score'],1),round(z['margin'],1),'anti',z['anti']['word'] if z['anti'] else None,round(z['antiscore'],1),z['start'],z['finish'])
print('false examples')
for z in sorted([z for z in rows if not z['good']],key=lambda q:-(q['score']-q['antiscore']))[:20]:print(z['ii'],z['word'],round(z['score'],1),round(z['margin'],1),'anti',z['anti']['word'] if z['anti'] else None,round(z['antiscore'],1),z['start'],z['finish'])
pickle.dump(rows,open(f'/tmp/lattice-{TAG}-targetcomp.pkl','wb'))
