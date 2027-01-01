import pickle,sys,glob
sys.path.insert(0,'/tmp');sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from scanword_duration_explicit_lib import duration_cost_matrix
from build_fleurs_phone_rules import load_entries
words=set()
for p in glob.glob('/tmp/lattice-fullspandur-[0-9]*.pkl'):
 for z in pickle.load(open(p,'rb')):words.add(z['word'])
entries=load_entries();durstats=pickle.load(open('/tmp/fleurs-phone-durations-acoustic-aligned-r2.pkl','rb'))['phones']
out={}
for w in sorted(words):
 if w in entries:out[w]=float(duration_cost_matrix(entries[w],durstats,24)[:,1:].min(axis=1).sum())
pickle.dump(out,open('/tmp/duration-min-cache.pkl','wb'))
print('cached',len(out),'of',len(words))
