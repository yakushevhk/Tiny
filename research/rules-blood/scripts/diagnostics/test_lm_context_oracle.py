# Explicit n-gram context + acoustic fusion oracle for morphological-neighbor discrimination.
# Uses only adaptation transcripts for counts; validation rows supply acoustic/context evaluation.
import sys,json,pickle,collections,re,math
import numpy as np
sys.path.insert(0,'/tmp')
import anti_lexicon_lib as AL
sys.path.insert(0,'/home/ubuntu/repos/Tiny/research/rules-blood/scripts')
from build_fleurs_phone_rules import load_entries
from test_boundary_shift_oracle import load_model as load_wb,make_builder
from test_crossctx_oracle_competition import load as load_cc,make_seq,row_positions,basefor

def norm(s):return re.findall('[а-яё]+',s.casefold())
def ngrams():
 uni=collections.Counter();bi=collections.Counter();prevc=collections.Counter()
 for line in open('/tmp/tiny-fleurs-teacher-traces-upstream/beam1/fulltrain/index.jsonl'):
  ws=norm(json.loads(line)['normalized_text']);uni.update(ws)
  for a,b in zip(ws,ws[1:]):bi[(a,b)]+=1;prevc[a]+=1
 N=sum(uni.values());V=len(uni)
 def lp_cond(w,prev,alpha=1.0):
  # add-alpha unigram-interpolated bigram
  return math.log((bi[(prev,w)]+alpha*((uni[w]+1)/(N+V)))/(prevc[prev]+alpha))
 return lp_cond

def acoustic_rows(weight=0.5,shift=-10,pad=4):
 wm,wpmf,wa=load_wb('/tmp/triphone-gaussian-hiddenflux22-16-adapttrain.pkl');entries=load_entries();wbuild=make_builder(wm,wpmf,entries,'adaptive')
 cm,cpmf,ca=load_cc('/tmp/triphone-gaussian-crossctx22-backoff32.pkl');neigh=pickle.load(open('/tmp/antilexicon-neighbors-msw100.pkl','rb'))['neighbors']
 rows=[]
 for x in open('/home/ubuntu/repos/Tiny/research/rules-blood/data/fleurs-ru-exact-speaker-manifest.jsonl'):
  r=json.loads(x)
  if r['split']=='validation':rows.append(r)
 traces={json.loads(x)['id']:json.loads(x) for x in open('/tmp/tiny-fleurs-teacher-traces/beam1/validation/index.jsonl')}
 wc={};ccache={};out=[]
 def ws(word,T):
  key=(word,T)
  if key not in wc:wc[key]=wbuild(word,T)
  return wc[key]
 def cs(word,left,right,T):
  key=(word,left,right,T)
  if key not in ccache:ccache[key]=make_seq(cm,cpmf,entries,word,left,right,T)
  return ccache[key]
 for row in rows:
  trace=traces[row['id']];words=trace['normalized_text'].split();wph=[[p.casefold() for p in entries[w]] if w in entries else None for w in words];Z,ta,tb=basefor(row['path'])
  for wi,w,ea,eb in row_positions(row,trace):
   if w not in neigh:continue
   fa=max(0,int(round(ea*4-14-ta))+shift-pad);fb=min(len(Z),max(fa+2,int(round(eb*4-14-ta))+shift+pad));Zi=Z[fa:fb]
   if len(Zi)<4:continue
   leftph=wph[wi-1][-1] if wi>0 and wph[wi-1] else '<w>';rightph=wph[wi+1][0] if wi+1<len(wph) and wph[wi+1] else '</w>'
   def ac(word):
    s,t,f=ws(word,len(Zi));cw=AL.strict_cost_mixed(Zi,np.array(s,dtype=np.int64),np.array(t,dtype=np.int64),*wa)
    ss,tt,mm=cs(word,leftph,rightph,len(Zi));cc=AL.strict_cost_mixed(Zi,np.array(ss,dtype=np.int64),np.array(tt,dtype=np.int64),*ca)
    if cw>=1e80:return weight*cc
    if cc>=1e80:return cw
    return cw+weight*cc
   target=ac(w);comps=[]
   for x in neigh[w][:12]:
    c=ac(x['word'])
    if c<1e80:comps.append((c,x['word']))
   if comps:
    bc,bw=min(comps)
    prev=words[wi-1] if wi>0 else '<s>';nxt=words[wi+1] if wi+1<len(words) else '</s>'
    out.append({'target':target,'best':bc,'word':w,'bestword':bw,'len':len(Zi),'prev':prev,'next':nxt,'cands':[x['word'] for x in neigh[w][:12]]})
 return out

def main():
 rows=acoustic_rows();lp=ngrams();print('acoustic n',len(rows),'base win',np.mean([r['target']<=r['best'] for r in rows]),flush=True)
 for beta in [0.1,0.3,1,3,10]:
  margins=[]
  for r in rows:
   def lm(word):
    a=lp(word,r['prev']) if r['prev']!='<s>' else 0.0
    b=lp(r['next'],word) if r['next']!='</s>' else 0.0
    return -(a+b)
   tl=lm(r['word'])
   # re-score best competitor under same LM; candidate set stored but acoustic best may change after LM.
   # This diagnostic only has acoustic best cost, so first-order correction underestimates gains when a different competitor wins.
   bl=lm(r['bestword'])
   margins.append((r['target']+beta*tl)-(r['best']+beta*bl))
  print('beta',beta,'win',float(np.mean(np.array(margins)<=0)),'med',float(np.median(margins)),flush=True)
 pickle.dump(rows,open('/tmp/lm-context-acoustic-rows.pkl','wb'))
if __name__=='__main__':main()
