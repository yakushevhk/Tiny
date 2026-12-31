import pickle,glob,json,re,os,numpy as np,collections,gc
lm=np.load('/tmp/ruwiki-sparse-lm-top20000-alpha3.npz');vocab=list(map(str,lm['vocab'].tolist()));vi={w:i for i,w in enumerate(vocab)}
targets=set(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
out=[]
for lp in sorted(glob.glob('/tmp/lattice-ascfinal-[0-9]*.pkl'),key=lambda p:int(p.rsplit('-',1)[1].split('.')[0])):
 ii=int(lp.rsplit('-',1)[1].split('.')[0])
 bp=glob.glob(f'/tmp/beam-config-asc01lowidx{ii}-*.pkl')
 if not bp:continue
 x=pickle.load(open(bp[0],'rb'));LX=x['endnow'];refs=x.get('refs',[])
 for z in pickle.load(open(lp,'rb')):
  if z['word'] not in targets or z['word'] not in vi:continue
  li=vi[z['word']]
  # direct rank at candidate end and best rank within central half
  def rankat(t):
   t=max(0,min(LX.shape[0]-1,t));vv=LX[t,li];return int((LX[t]<vv).sum()) if np.isfinite(vv) else 999999
  a=z['start'];b=z['finish'];mid=list(range(a+(b-a)//4,b-(b-a)//4+1))
  rr=min(rankat(t) for t in mid) if mid else rankat(b)
  out.append({'ii':ii,'word':z['word'],'start':a,'finish':b,'score':z['score'],'good':z.get('good',False),'rankend':rankat(b),'rankbest':rr})
 del x,LX;gc.collect()
pickle.dump(out,open('/tmp/rankfeature.pkl','wb'))
print('n',len(out),'good',sum(z['good'] for z in out))
for key in ['rankend','rankbest']:
 for th in [5,20,50,200,1000]:
  print(key,th,'goodcov',sum(z['good'] and z[key]<=th for z in out),'bad',sum((not z['good']) and z[key]<=th for z in out))
print('examples good')
for z in sorted([z for z in out if z['good']],key=lambda q:q['rankbest'])[:30]:print(z)
print('examples bad lowrank')
for z in sorted([z for z in out if not z['good']],key=lambda q:q['rankbest'])[:30]:print(z)
