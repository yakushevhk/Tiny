exec(open('/tmp/probe_competitor_scan_matrix.py').read().split('\ncases=')[0])
entries=dict(entries)
variants={
'buʂ':['b','u','ʂ'],'bʊʂ':['b','ʊ','ʂ'],'bɵʂ':['b','ɵ','ʂ'],'buʂə':['b','u','ʂ','ə'],'bʊʂə':['b','ʊ','ʂ','ə'],
'bbush':['b','u','ʂ'],'bolshe':['b','o','ʎ','ʂ','ɨ']}
for w,ph in variants.items():entries[w]=ph
out,miss=scan_window('ru-0020-1622',list(variants),390,540,0.0)
print(out,flush=True)
