# Build corpus-frequency-weighted explicit Russian phone bigram/initial costs from
# licensed Wikipedia aggregate unigrams plus the open MFA pronunciation lexicon.
import sys,pickle,numpy as np,json
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from build_fleurs_phone_rules import load_entries
pmf=pickle.load(open('/tmp/fleurs-phone-backoff-blankaware22-mix16.pkl','rb'))
phones=list(pmf['phones']);pidx={p:i for i,p in enumerate(phones)};V=len(phones)
cnt=np.ones((V,V),dtype=np.float64)*0.1;initial=np.ones(V,dtype=np.float64)*0.1
wiki=pickle.load(open('/tmp/ruwiki-ngrams-10g.pkl','rb'))['uni'];entries=load_entries();used=0;missing=0
for ww,pp in entries.items():
 weight=float(wiki.get(ww,0.0))
 if weight<=0 or not pp:continue
 qq=[pidx.get(str(x).casefold()) for x in pp];qq=[x for x in qq if x is not None]
 if not qq:missing+=1;continue
 initial[qq[0]]+=weight;used+=1
 for a,b in zip(qq,qq[1:]):cnt[a,b]+=weight
pcost=-np.log(cnt/cnt.sum(axis=1,keepdims=True)).astype(np.float32)
icost=-np.log(initial/initial.sum()).astype(np.float32)
np.savez('/tmp/ruwiki-mfa-phone-bigram.npz',phones=np.array(phones,dtype=str),counts=cnt.astype(np.float32),initial_counts=initial.astype(np.float32),costs=pcost,initial_costs=icost)
print(json.dumps({'used_words':used,'missing':missing,'phones':V,'out':'/tmp/ruwiki-mfa-phone-bigram.npz'}))
