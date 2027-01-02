# Broader Wikipedia/MFA anti-neighbor artifact: nearest edit neighbors plus frequent same-initial competitors.
import sys,json,pickle,numpy as np,time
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
t0=time.time();entries=load_entries();lm=np.load('/tmp/ruwiki-sparse-lm-top20000-alpha3.npz');lv=list(map(str,lm['vocab']));lmi={w:i for i,w in enumerate(lv)}
targets=sorted(json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon'])
vocab=sorted(w for w in lv if w in entries);ph={w:[p.casefold() for p in entries[w]] for w in vocab};out={}
for t in targets:
 tp=ph.get(t,[]);vals=[]
 for w in vocab:
  if w==t:continue
  wp=ph[w];pe=edit(tp,wp);ce=edit(t,w);cp=prefix(t,w);pp=prefix(tp,wp)
  score=pe+0.35*ce-0.35*min(cp,6)-0.2*min(pp,6)+0.15*abs(len(wp)-len(tp))
  if cp>=3 or pp>=2 or pe<=3 or ce<=2 or (cp>=1 and pe<=5):vals.append((score,w,pe,ce,cp,float(lm['unigram'][lmi[w]])))
 vals.sort();chosen=[];seen=set()
 for z in vals[:64]:chosen.append(z);seen.add(z[1])
 initial=[]
 for w in vocab:
  if w==t or w in seen:continue
  wp=ph[w]
  if (tp and wp and wp[0]==tp[0]) or w[:1]==t[:1]:initial.append((float(lm['unigram'][lmi[w]]),w,edit(tp,wp),edit(t,w),prefix(t,w)))
 initial.sort() # lowest cost = most frequent in this cost representation
 for uni,w,pe,ce,cp in initial[:32]:
  score=pe+0.35*ce-0.35*min(cp,6)+10.0;chosen.append((score,w,pe,ce,cp,uni));seen.add(w)
 out[t]=[{'word':w,'score':float(sc),'phone_edit':pe,'char_edit':ce,'char_prefix':cp,'lm_unigram':fr} for sc,w,pe,ce,cp,fr in chosen]
res={'format':'antilexicon-neighbors-v5-wiki20k','targets':targets,'neighbors':out,'vocab_size':len(vocab),'provenance':'Wikipedia top20k sparse-LM vocabulary intersected with open MFA pronunciation lexicon; explicit orthographic/phonetic edit distances'}
pickle.dump(res,open('/tmp/antilexicon-neighbors-msw100-v5.pkl','wb'))
print('done',len(out),'vocab',len(vocab),'sec',time.time()-t0)
for t in ['как','хотел','всем','для','страны']:
 print(t,'len',len(out[t]),'first',[z['word'] for z in out[t][:12]],'idx',[(q,next((i for i,z in enumerate(out[t]) if z['word']==q),None)) for q in ['когда','хотя','совсем','пострадал','страха']])
