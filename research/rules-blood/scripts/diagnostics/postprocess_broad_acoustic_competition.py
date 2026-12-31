# Acoustic-only broad antiword competition over verifier scan rows.
import pickle,glob,json,os,collections
TAG=os.environ.get('OUTTAG','broad20full')
targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
rows=[];byrow=collections.defaultdict(list)
for p in sorted(glob.glob(f'/tmp/lattice-{TAG}-[0-9]*.pkl')):
 ii=int(p.rsplit('-',1)[1].split('.')[0])
 for z in pickle.load(open(p,'rb')):z['ii']=ii;rows.append(z);byrow[ii].append(z)
def inter(z,q):return max(0,min(z['finish'],q['finish'])-max(z['start'],q['start'])+1)
def ovfrac(z,q):
 ii=inter(z,q);return ii/max(1,min(z['finish']-z['start']+1,q['finish']-q['start']+1))
def nms(acc):
 out=[]
 for z in sorted(acc,key=lambda q:-q['adj']):
  if all(z['ii']!=q['ii'] or ovfrac(z,q)<0.3 for q in out):out.append(z)
 return out
trows=[]
for z in rows:
 if z['word'] not in targets:continue
 comp=[]
 for q in byrow[z['ii']]:
  if q['word'] in targets:continue
  ii=inter(z,q);ovt=ii/max(1,z['finish']-z['start']+1);ova=ii/max(1,q['finish']-q['start']+1)
  if ovt>=0.35 or ova>=0.5:comp.append((q['score'],q,ovt,ova))
 anti=max(comp,default=None,key=lambda x:x[0])
 z['anti']=anti[1] if anti else None;z['antiscore']=anti[0] if anti else -999.0;z['margin']=z['score']-z['antiscore']
 trows.append(z)
print('rowsfiles',len(set(z['ii'] for z in rows)),'targetcand',len(trows),'strictgood',sum(z['good'] for z in trows))
for dl in [0,1,2,4,6]:
 # choose the strongest overlapping antiword under the same duration-adjusted scale
 for z in trows:
  comp=[]
  for q in byrow[z['ii']]:
   if q['word'] in targets:continue
   ii=inter(z,q);ovt=ii/max(1,z['finish']-z['start']+1);ova=ii/max(1,q['finish']-q['start']+1)
   if ovt>=0.35 or ova>=0.5:comp.append((q['score']-dl*q['durz'],q))
  aa=max(comp,default=None,key=lambda x:x[0])
  z['adj']=z['score']-dl*z['durz'];z['adjanti']=aa[0] if aa else -999.0;z['adjmargin']=z['adj']-z['adjanti']
 for th in [0,10,15,20,25,30]:
  for mar in [-20,-10,0,10,20]:
   acc=nms([z for z in trows if z['adj']>=th and z['adjmargin']>=mar])
   tp=sum(z['good'] for z in acc);fp=sum(not z['good'] for z in acc)
   neg=sorted(set(z['ii'] for z in acc if z['ii']>=78))
   print('cfg dl',dl,'th',th,'mar',mar,'n',len(acc),'tpfp',tp,fp,'negfa_rows',len(neg),neg)
print('good score/margin distribution')
for z in sorted([z for z in trows if z['good']],key=lambda q:-q['score'])[:30]:print(z['ii'],z['word'],round(z['score'],1),round(z['margin'],1),z['start'],z['finish'],'anti',z['anti']['word'] if z['anti'] else None,round(z['antiscore'],1))
print('false residual high')
for z in sorted([z for z in trows if not z['good']],key=lambda q:-(q['score']+min(q['margin'],0)))[:30]:print(z['ii'],z['word'],round(z['score'],1),round(z['margin'],1),z['start'],z['finish'],'anti',z['anti']['word'] if z['anti'] else None,round(z['antiscore'],1))
pickle.dump(trows,open(f'/tmp/lattice-{TAG}-acousticcomp.pkl','wb'))
