#!/usr/bin/env python3
"""Analyze the en/ru/uk tinyasr tokenizer and tokenize Russian/code-switched text exactly as training does."""
import argparse,csv,json,os,re,sys
from pathlib import Path
from collections import Counter

def script_class(s):
 if s.startswith('<dup:'):return 'duplicate_shared'
 if s.startswith('<') and s.endswith('>'):return 'control'
 body=s.replace('▁','')
 if not body:return 'boundary'
 has_cyr=bool(re.search(r'[\u0400-\u04FF]',body))
 has_lat=bool(re.search(r'[A-Za-z]',body))
 has_dig=bool(re.search(r'\d',body))
 if has_cyr and has_lat:return 'mixed_script'
 if has_cyr:return 'cyrillic'
 if has_lat:return 'latin'
 if has_dig:return 'digit'
 return 'punct_symbol'

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--model-manifest',default='data/dump-en-ru-uk/manifest.json')
 p.add_argument('--tokenizer-dir',default='reference/tokenizer')
 p.add_argument('--outdir',default='data/tokenizer-analysis')
 a=p.parse_args()
 root=Path(__file__).resolve().parents[1]
 man=json.load(open(root/a.model_manifest if not Path(a.model_manifest).is_absolute() else a.model_manifest,encoding='utf8'))
 pieces=man['pieces'];shared=man['cfg']['shared'];size=man['cfg']['lang_size']
 outdir=Path(a.outdir)
 if not outdir.is_absolute():outdir=root/outdir
 outdir.mkdir(parents=True,exist_ok=True)
 rows=[]
 for i,x in enumerate(pieces):
  if i<shared:block='shared';local=i
  else:
   k=(i-shared)//size;local=(i-shared)%size;block=['en','ru','uk'][k] if k<3 else f'lang{k}'
  body=x.replace('▁','')
  rows.append(dict(id=i,piece=x,block=block,local_id=local,chars=len(body),bytes=len(x.encode()),
                   word_start=x.startswith('▁'),uppercase=any(c.isupper() for c in body),
                   cyrillic=bool(re.search(r'[\u0400-\u04FF]',body)),latin=bool(re.search(r'[A-Za-z]',body)),
                   digit=bool(re.search(r'\d',body)),cls=script_class(x),
                   ukr_specific=bool(re.search(r'[єЄіІїЇґҐ]',body)),ru_specific=bool(re.search(r'[ёЁъЪыЫэЭщЩ]',body))))
 with open(outdir/'pieces-classified.csv','w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 stats={}
 for block in ['shared','en','ru','uk']:
  rr=[r for r in rows if r['block']==block]
  stats[block]=dict(count=len(rr),classes=Counter(r['cls'] for r in rr),word_start=sum(r['word_start'] for r in rr),
                    uppercase=sum(r['uppercase'] for r in rr),digit=sum(r['digit'] for r in rr),
                    ukr_specific=sum(r['ukr_specific'] for r in rr),ru_specific=sum(r['ru_specific'] for r in rr),
                    max_chars=max((r['chars'] for r in rr),default=0),
                    single_char=sum(r['chars']==1 for r in rr),
                    len_hist=Counter(r['chars'] for r in rr))
 # Exact training tokenizer wrapper.
 os.environ['V5_LANGS']='en,ru,uk';os.environ['V5_TOK_SIZE']='1024';os.environ['V5_MIXED_SPLIT']='1'
 tokdir=a.tokenizer_dir if Path(a.tokenizer_dir).is_absolute() else root/a.tokenizer_dir
 sys.path.insert(0,str(root/'reference/train/support'))
 import v5tok
 tok=v5tok.Tokenizer(str(tokdir))
 examples=[
  'Привет, как дела?',
  'Стоимость четыреста двадцать пять тысяч рублей.',
  'Двадцать пять миллионов триста тысяч.',
  'Ноль целых пять десятых.',
  'Я использую ChatGPT и Telegram каждый день.',
  'IT-отдел прислал fix для YouTube-клиента.',
  'Так. Что же я там искала?',
  'Заходи в Discord-сервер после standup.',
  'WiFi работает через 5 GHz.',
  'Встреча 17 марта в 19:30.',
 ]
 enc=[]
 for text in examples:
  ids=tok.encode(text,'ru')
  enc.append(dict(text=text,ids=ids,pieces=[tok.pieces[i] for i in ids],decoded=tok.decode(ids),count=len(ids)))
 interesting={
  'ru_first_80':pieces[shared+size:shared+size+80],
  'ru_last_80':pieces[shared+2*size-80:shared+2*size],
  'ru_longest':sorted((r for r in rows if r['block']=='ru'),key=lambda r:r['chars'],reverse=True)[:40],
  'ru_with_ukrainian_letters':[r for r in rows if r['block']=='ru' and re.search(r'[єЄіІїЇґҐ]',r['piece'])],
  'uk_with_russian_letters':[r for r in rows if r['block']=='uk' and re.search(r'[ёЁъЪыЫэЭщЩ]',r['piece'])],
 }
 report=dict(stats=stats,examples=enc,interesting=interesting)
 # Counters aren't JSON serializable as nested custom objects? They are dict subclasses, but convert recursively.
 def clean(x):
  if isinstance(x,Counter):return dict(x)
  if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
  if isinstance(x,list):return [clean(v) for v in x]
  return x
 (outdir/'tokenizer-report.json').write_text(json.dumps(clean(report),ensure_ascii=False,indent=2),encoding='utf8')
 print(json.dumps(clean(stats),ensure_ascii=False,indent=2))
 print('wrote',outdir)
if __name__=='__main__':main()
