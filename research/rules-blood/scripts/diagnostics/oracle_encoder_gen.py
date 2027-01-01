import json,numpy as np,os
# train centroids from 150 rows, classify validation-row encoder frames
d='/tmp/tiny-fleurs-teacher-traces-upstream-activations/beam1/fulltrain/'
rows=[]
for line in open(d+'index.jsonl'):
 r=json.loads(line)
 if os.path.exists(d+r['id']+'-encoder_output.f32bin') and os.path.exists(d+r['id']+'.final.json'):rows.append(r)
rows=rows[:150]
pool={}
for r in rows:
 E=np.fromfile(d+r['id']+'-encoder_output.f32bin',dtype=np.float32).reshape(r['encoder_frames'],-1)
 x=json.load(open(d+r['id']+'.final.json'))
 for e in [z for z in x.get('forced_events',[]) if not z.get('blank')]:
  c=str(e.get('piece','')).casefold();a=int(e['frame']);b=min(len(E),a+int(e.get('duration',1)))
  if b>a:pool.setdefault(c,[]).append(E[a:b])
cls={c:np.concatenate(v,axis=0) for c,v in pool.items() if sum(len(z) for z in v)>=30}
names=sorted(cls);C=np.stack([cls[c].mean(0) for c in names]);Cn=C/(np.linalg.norm(C,axis=1,keepdims=True)+1e-9)
dv='/tmp/tiny-fleurs-teacher-traces-exact-activations88/beam1/validation/'
vrows=[]
for line in open(dv+'index.jsonl'):
 r=json.loads(line)
 if os.path.exists(dv+r['id']+'-encoder_output.f32bin') and os.path.exists(dv+r['id']+'.final.json'):vrows.append(r)
print('validation rows',len(vrows))
vpool={}
for r in vrows[:40]:
 E=np.fromfile(dv+r['id']+'-encoder_output.f32bin',dtype=np.float32).reshape(r['encoder_frames'],-1)
 x=json.load(open(dv+r['id']+'.final.json'))
 for e in [z for z in x.get('forced_events',[]) if not z.get('blank')]:
  c=str(e.get('piece','')).casefold();a=int(e['frame']);b=min(len(E),a+int(e.get('duration',1)))
  if b>a and c in cls:vpool.setdefault(c,[]).append(E[a:b])
tot=0;cor=0;ranksum=[]
for c,v in vpool.items():
 X=np.concatenate(v,axis=0)
 Xn=X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-9)
 sims=Xn@Cn.T;ti=names.index(c)
 for i in range(len(X)):
  order=np.argsort(-sims[i]);rk=int(np.where(order==ti)[0][0]);ranksum.append(rk);tot+=1;cor+=int(rk==0)
print('validation frames',tot,'oracle top1',round(cor/max(1,tot),3),'medrank',int(np.median(ranksum)))
