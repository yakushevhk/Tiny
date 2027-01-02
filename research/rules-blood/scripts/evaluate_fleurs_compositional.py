#!/usr/bin/env python3
"""Evaluate cross-corpus FLEURS phone-composite templates on MSC commands.

Offline negative/boundary evidence: the composed templates are explicit MFCC/DTW rules,
but their units come from continuous FLEURS speech rather than isolated MSC commands.
"""
import json,sys,importlib.util
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(Path(__file__).parent))
import build_teacher_rules as B
from build_rule_artifacts import readwav
from dtw_numba import dtw_matrix,pack
from build_fleurs_phone_rules import load_entries,map_units,context_keys
spec=importlib.util.spec_from_file_location('tok',ROOT/'research/rules-blood/scripts/validate_tokenizer_roundtrip.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
inv,pieces_all=m.load();allowed=m.russian_allowed(pieces_all,inv['settings'])
art=json.load(open(ROOT/'research/rules-blood/artifacts/fleurs-phone-prototypes.json'));units=art['units'];units_ci=art.get('units_context_independent',{})
entries=load_entries();rows=[json.loads(x) for x in open(ROOT/'research/rules-blood/data/msc-ru-manifest.jsonl')]
texts=sorted(set(x['text'] for x in rows));templates=[];missing={}
for text in texts:
 words=text.split();v=' '.join([words[0][:1].upper()+words[0][1:]]+words[1:]);ids=m.encode_phrase(pieces_all,allowed,v);pieces=[pieces_all[i] for i in ids]
 try:u,st,en=map_units(text,pieces,entries);keys=context_keys(u,st,en)
 except Exception as e:missing[text]=['map '+str(e)];continue
 miss=[];use=[]
 for k in keys:
  center=k.split('|')[1]
  if k in units:use.append((k,units[k]))
  elif center in units_ci:use.append(('CI|'+center,units_ci[center]))
  else:miss.append(k)
 if miss:missing[text]=miss;continue
 frames=np.concatenate([np.array(z['variants'][0])[:,:13] for k,z in use],axis=0)
 templates.append({'label':text.split()[0] if ' ' not in text else text,'text':text,'frames':frames,'keys':keys})
# label ids in MSC are english labels, not text. Need map text->label
text2label={x['text']:x['label'] for x in rows}
for t in templates:t['label']=text2label[t['text']]
summary={'composed':len(templates),'missing_texts':len(missing),'missing_examples':list(missing.items())[:5],'splits':{}}
print('composed',len(templates),'missingtexts',len(missing),'missing examples',list(missing.items())[:3])
if templates:
 for split in ['validation','heldout']:
  rr=[x for x in rows if x['split']==split]
  feats=[]
  W=np.array([1.0]*5+[0.55]*8)
  for x in rr:feats.append(np.array(B.with_delta(B.uv_detail(readwav(x['path']),feature_mode='cep')[0],'cep'))[:,:13]*W)
  tp=[]
  for z in templates:tp.append(np.array(z['frames'])[:,:13]*W)
  X,L=pack(feats);T,TL=pack(tp,maxlen=200);D=dtw_matrix(X,L,T,TL)
  labs,S=B.label_scores(D,list(range(len(tp))),[z['label'] for z in templates]);order=np.argsort(S,axis=1)
  corr=sum(x['label']==labs[o[0]] for x,o in zip(rr,order));covered=set(z['label'] for z in templates);sub=[(x,o) for x,o in zip(rr,order) if x['label'] in covered];subcorr=sum(x['label']==labs[o[0]] for x,o in sub);summary['splits'][split]={'rows':len(rr),'correct':corr,'accuracy':corr/len(rr),'covered_rows':len(sub),'covered_correct':subcorr,'covered_accuracy':subcorr/max(1,len(sub))};print(split,corr,len(rr),corr/len(rr),'covered-rows',len(sub),'covered-correct',subcorr,'covered-acc',subcorr/max(1,len(sub)))
out=ROOT/'research/rules-blood/results/fleurs-compositional-eval.json';out.write_text(json.dumps({'summary':summary,'note':'Negative cross-corpus compositional generalization evidence; not a production runtime result.'},ensure_ascii=False,indent=2))
