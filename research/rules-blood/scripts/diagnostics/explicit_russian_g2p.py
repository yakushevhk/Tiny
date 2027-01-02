# Explicit deterministic Russian G2P baseline for pronunciation coverage research.
# This is intentionally rule-readable: no learned model, no neural component, no hidden weights.
# It produces a small variant set because stress is unknown in orthographic input.

def soft(c):
 return {'б':'bʲ','в':'vʲ','г':'ɟ','д':'dʲ','з':'zʲ','к':'ɟ','л':'ʎ','м':'mʲ','н':'ɲ','п':'pʲ','р':'rʲ','с':'sʲ','т':'tʲ','ф':'fʲ','х':'ç'}.get(c)
def hard(c):
 return {'б':'b','в':'v','г':'ɡ','д':'d̪','з':'z̪','к':'k','л':'ɫ','м':'m','н':'n̪','п':'p','р':'r','с':'s̪','т':'t̪','ф':'f','х':'x'}.get(c)
VOWELS=set('аоуыэиeяёю')
MAPV={'а':'a','о':'o','у':'u','ы':'ɨ','э':'ɛ','и':'i','е':'e','я':'a','ё':'o','ю':'u'}
SOFTV=set('еиэяёю')
def devoice(p):
 return {'b':'p','bʲ':'pʲ','v':'f','vʲ':'fʲ','ɡ':'k','ɟ':'c','d̪':'t̪','dʲ':'tʲ','z̪':'s̪','zʲ':'sʲ','ʐ':'ʂ'}.get(p,p)
def g2p_word(w,reduce_final=False):
 # High-frequency exceptional genitive/pronoun spellings.
 if w=='его':return ['j','ɪ','v','o'] if not reduce_final else ['j','ɪ','v','ə']
 out=[];pending=None
 letters=list(w)
 for i,ch in enumerate(letters):
  nxt=letters[i+1] if i+1<len(letters) else ''
  if ch in 'бвгдзклмнпрстфх':
   p=soft(ch) if (nxt in SOFTV or nxt=='ь') else hard(ch)
   if p is None:p=hard(ch)
   # Genitive -ого/-его and the exceptional сегодня pronounce orthographic г as /v/.
   if ch=='г' and ((i>=2 and w[i-2:i+1] in ('ого','его')) or (w=='сегодня' and i==2)):p='v'
   # Adjacent obstruent devoicing assimilation (всем -> [f sʲ e m]).
   if nxt in 'пфктсшщцчх':p=devoice(p)
   # word-final obstruent devoicing; sonorants are unchanged
   if nxt=='' or (nxt=='ь' and i+1==len(letters)-1):p=devoice(p)
   out.append(p)
  elif ch=='ц':out.append('t̪s̪')
  elif ch=='ч':out.append('ʂ' if ch=='ч' and nxt=='т' else 'tɕ')
  elif ch=='ш':out.append('ʂ')
  elif ch=='ж':out.append('ʐ' if nxt else 'ʂ')
  elif ch=='щ':out.append('ɕː')
  elif ch=='й':out.append('j')
  elif ch in MAPV:
   prev=letters[i-1] if i else ''
   vow=MAPV[ch]
   if ch in 'яёюе' and (i==0 or prev in VOWELS or prev in 'ьъ'):out.append('j')
   # optional final open-syllable reduction variant is handled by reduce_final
   if reduce_final and i==len(letters)-1 and ch in 'ао':vow='ə'
   elif reduce_final and i>=len(letters)-2 and ch in 'еоа':vow={'а':'ə','о':'ə','е':'ɪ'}[ch]
   out.append(vow)
  elif ch in 'ьъ':
   pass
 return out

def variants(w):
 base=g2p_word(w,False);red=g2p_word(w,True)
 # Stress is unknown, so include a broadly reduced variant in addition to local
 # final reduction. The finite-state acoustic verifier chooses among variants.
 allred=[]
 for p in base:
  allred.append({'a':'ə','o':'ə','e':'ɪ','i':'ɪ','u':'ʊ'}.get(p,p))
 out=[]
 for v in (base,red,allred):
  if v and v not in out:out.append(v)
 return out

def load_mfa_lexicon():
 import json
 return json.load(open('/home/ubuntu/repos/Tiny/research/rules-blood/data/ru-mfa-pronunciation-msw100.json'))['lexicon']
if __name__=='__main__':
 import sys
 for w in sys.argv[1:] or ['буш','буша','всем','приветствовал','заявление','мориори','венесуэльцев']:
  print(w,variants(w))
