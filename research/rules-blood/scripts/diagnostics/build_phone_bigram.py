# Build explicit phone bigram transition statistics from licensed upstream train transcripts.
# Text/pronunciation statistics only; audio teacher is not needed for this artifact.
import sys,json,re,pickle
import numpy as np
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from build_fleurs_phone_rules import load_entries

def main():
 entries=load_entries();rows=[json.loads(x) for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-upstream-adapttrain-manifest.jsonl')]
 phones=set()
 seqs=[];missing=0
 for r in rows:
  seq=[]
  for w in re.findall('[а-яё]+',r['ref'].casefold()):
   if w not in entries:missing+=1;continue
   ph=[p.casefold() for p in entries[w]]
   seq.extend(ph)
  if len(seq)>1:seqs.append(seq);phones.update(seq)
 phones=sorted(phones);pi={p:i for i,p in enumerate(phones)};n=len(phones)
 counts=np.zeros((n,n),dtype=np.int32);uni=np.zeros(n,dtype=np.int32)
 for seq in seqs:
  ids=[pi[p] for p in seq]
  for p in ids:uni[p]+=1
  for a,b in zip(ids,ids[1:]):counts[a,b]+=1
 obj={'format':'tiny-explicit-phone-bigram-v1','phones':phones,'counts':counts,'unigram':uni,'rows':len(rows),'used_rows':len(seqs),'missing_words':missing,'license':'CC-BY-4.0 FLEURS upstream train + CC-BY-4.0 MFA Russian pronunciation dictionary','provenance':'canonical pronunciation-expanded transcript phone bigrams; adaptation train only'}
 pickle.dump(obj,open('/tmp/fleurs-phone-bigram-adapttrain.pkl','wb'))
 print('phones',n,'transitions',int(counts.sum()),'rows',len(seqs),'missing words',missing,'out /tmp/fleurs-phone-bigram-adapttrain.pkl')
if __name__=='__main__':main()
