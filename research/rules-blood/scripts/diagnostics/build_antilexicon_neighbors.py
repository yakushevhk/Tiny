# Orthographic/phonetic neighborhood artifact for targeted anti-lexicon competition.
# Neighborhoods avoid invalid global comparison of uncalibrated continuous-density scores.
import sys,json,pickle
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from build_fleurs_phone_rules import load_entries

def edit(a,b):
 prev=list(range(len(b)+1))
 for i,x in enumerate(a,1):
  cur=[i]
  for j,y in enumerate(b,1):cur.append(min(prev[j]+1,cur[-1]+1,prev[j-1]+(x!=y)))
  prev=cur
 return prev[-1]

def prefix(a,b):
 n=0
 for x,y in zip(a,b):
  if x!=y:break
  n+=1
 return n
entries=load_entries();counts=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-upstream-vocabulary-adapttrain.json'))
targets=sorted(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
vocab=sorted(w for w,v in counts.items() if v>=1 and w in entries)
ph={w:[p.casefold() for p in entries[w]] for w in vocab}
out={}
for t in targets:
 tp=ph.get(t,[]);vals=[]
 for w in vocab:
  if w==t:continue
  wp=ph[w];pe=edit(tp,wp);ce=edit(t,w);cp=prefix(t,w);pp=prefix(tp,wp)
  # Prefer long shared morphological/phonetic prefix and short suffix edit.
  score=pe+0.35*ce-0.35*min(cp,6)-0.2*min(pp,6)+0.15*abs(len(wp)-len(tp))
  if cp>=3 or pp>=2 or pe<=3 or ce<=2:vals.append((score,w,pe,ce,cp,counts[w]))
 vals.sort()
 out[t]=[{'word':w,'score':float(sc),'phone_edit':pe,'char_edit':ce,'char_prefix':cp,'freq':fr} for sc,w,pe,ce,cp,fr in vals[:24]]
res={'format':'antilexicon-neighbors-v1','targets':targets,'neighbors':out,'vocab_size':len(vocab),'provenance':'adapttrain upstream vocabulary plus MFA pronunciations; explicit orthographic/phonetic edit distances'}
pickle.dump(res,open('/tmp/antilexicon-neighbors-msw100.pkl','wb'))
print('targets',len(out),'vocab',len(vocab),'examples')
for t in targets[:5]:print(t,[(x['word'],round(x['score'],2)) for x in out[t][:5]])
