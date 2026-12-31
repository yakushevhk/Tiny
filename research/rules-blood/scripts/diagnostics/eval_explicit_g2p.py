# Validate deterministic orthographic G2P baseline against MFA pronunciations.
import sys,json
sys.path.insert(0,'/tmp')
from explicit_russian_g2p import variants
lex=json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon']
def lev(a,b):
 d=list(range(len(b)+1))
 for i,x in enumerate(a,1):
  nd=[i]+[0]*len(b)
  for j,y in enumerate(b,1):nd[j]=min(nd[j-1]+1,d[j]+1,d[j-1]+(x!=y))
  d=nd
 return d[-1]
tot=exact=0;dist=phones=0;bad=[]
for w,v in lex.items():
 vv=variants(w);pv=v["phones"] if isinstance(v,dict) else v
 best=min(lev(p,pv) for p in vv);tot+=1;exact+=best==0;dist+=best;phones+=len(pv)
 if best>2 and len(bad)<20:bad.append((w,pv,vv,best))
print('words',tot,'exact',exact,exact/tot,'phone-edit/dist',dist,dist/max(1,phones),'bad examples',bad[:10])
