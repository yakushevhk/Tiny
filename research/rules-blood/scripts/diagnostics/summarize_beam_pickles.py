import pickle,glob,sys,os,json

def overlap(a,b,c,d):return max(0,min(b,d)-max(a,c)+1)
files=sorted(glob.glob(sys.argv[1] if len(sys.argv)>1 else '/tmp/beam-config-*.pkl'))
targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
rows={};posref=0;poshit=0;falsepos=0;negrows=0;negfalse=0;events=0
for f in files:
 x=pickle.load(open(f,'rb'));rows[x['row']]=x
for x in rows.values():
 ev=[]
 for w,(wi,aa,bb) in zip(x['words'],x['events']):
  if w not in targets:continue
  hit=any(w==rw and overlap(aa,bb,ra,rb)>=5 for rw,ra,rb in x['refs'])
  ev.append((w,aa,bb,hit));events+=1
 covered=set()
 for rw,ra,rb in x['refs']:
  posref+=1
  if any(w==rw and overlap(aa,bb,ra,rb)>=5 for w,aa,bb,h in ev):poshit+=1;covered.add((rw,ra,rb))
 false=sum(not h for *_,h in ev)
 if x['refs']:falsepos+=false
 else:negrows+=1;negfalse+=false
 print(x['row'],'refs',len(x['refs']),'hit_events',sum(h for *_,h in ev),'false_events',false,'ev',ev)
print('SUMMARY rows',len(rows),'posref',posref,'covered',poshit,'coverage',poshit/max(1,posref),'falsepos',falsepos,'negrows',negrows,'negfalse',negfalse,'negrate',negfalse/max(1,negrows))
