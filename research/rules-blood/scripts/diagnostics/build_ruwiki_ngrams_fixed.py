# Offline research-only Russian Wikipedia n-gram counts.
# Fixed normalization: remove only stress acute, then NFC-recompose so Cyrillic й
# (NFKD и + combining breve) survives as one letter instead of corrupting tokens.
# Source: wikimedia/wikipedia 20231101.ru, train-00000-of-00021.parquet.
# License family: Wikipedia text is CC BY-SA 4.0 / GFDL; only aggregate counts are retained.
import pyarrow.parquet as pq,collections,re,pickle,time,unicodedata,os
P='/tmp/ruwiki-train-00000.parquet';GROUPS=int(os.environ.get('GROUPS','10'))
pf=pq.ParquetFile(P);uni=collections.Counter();bi=collections.Counter();tri=collections.Counter();arts=0
pat=re.compile(r'[а-яё]+')
def toks(s):
 s=unicodedata.normalize('NFC',unicodedata.normalize('NFKD',s).replace('\u0301','')).replace('\xa0',' ').casefold()
 for sent in re.split(r'[.!?…]+',s):
  ws=pat.findall(sent)
  uni.update(ws);bi.update(zip(ws,ws[1:]));tri.update(zip(ws,ws[1:],ws[2:]))
for gi in range(min(GROUPS,pf.metadata.num_row_groups)):
 t=pf.read_row_group(gi,columns=['text']);arts+=t.num_rows
 for s in t['text'].to_pylist():toks(s)
 print('group',gi,'arts',arts,'uni',len(uni),'bi',len(bi),'tri',len(tri),'tokens',sum(uni.values()),flush=True)
out='/tmp/ruwiki-ngrams-10g-fixed.pkl'
pickle.dump({'uni':dict(uni),'bi':dict(bi),'tri':dict(tri),'articles':arts,'groups':min(GROUPS,pf.metadata.num_row_groups),'source':'wikimedia/wikipedia 20231101.ru train-00000-of-00021.parquet'},open(out,'wb'),protocol=4)
print({'out':out,'articles':arts,'uni':len(uni),'bi':len(bi),'tri':len(tri),'tokens':sum(uni.values())})
