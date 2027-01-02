#!/usr/bin/env python3
"""Build a checksummed manifest for the raw Russian MSC isolated-command corpus.

The audio stays in the local Hugging Face cache/directory and is not vendored.
The raw redistribution used here is `artur-muratov/multilingual-speech-commands-3lang-raw`
at revision 0a1e90d8c6783dc5376ecc9089d32dd75f44ed99, license metadata CC-BY-4.0.
"""
import argparse,datetime,hashlib,json,os,wave
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'research/rules-blood/data'
CANON='backward forward right left down up go stop on off yes no learn follow zero one two three four five six seven eight nine bed bird cat dog happy house read write tree visual wow'.split()
RU={
'backward':'назад','forward':'вперед','right':'направо','left':'налево','down':'вниз','up':'вверх','go':'иди','stop':'стой','on':'включи','off':'выключи','yes':'да','no':'нет','learn':'учись','follow':'следуй','zero':'ноль','one':'один','two':'два','three':'три','four':'четыре','five':'пять','six':'шесть','seven':'семь','eight':'восемь','nine':'девять','bed':'кровать','bird':'птица','cat':'кошка','dog':'собака','happy':'счастливый','house':'дом','read':'читай','write':'пиши','tree':'дерево','visual':'визуальный','wow':'ух ты'}
PHONEMES={
'backward':['n','a','z','a','t'],'forward':['f','p','e','r','o','t'],'right':['n','a','p','r','a','v','a'],'left':['n','a','l','e','v','a'],'down':['v','n','i','s'],'up':['v','v','e','r','x'],'go':['i','d','i'],'stop':['s','t','o','j'],'on':['v','k','l','u','ch','i'],'off':['v','y','k','l','u','ch','i'],'yes':['d','a'],'no':['n','e','t'],'learn':['u','ch','i','s'],'follow':['s','l','e','d','u','j'],'zero':['n','o','l'],'one':['a','d','i','n'],'two':['d','v','a'],'three':['t','r','i'],'four':['ch','e','t','y','r','e'],'five':['p','a','t'],'six':['sh','e','s','t'],'seven':['s','e','m'],'eight':['v','o','s','e','m'],'nine':['d','e','v','a','t'],'bed':['k','r','o','v','a','t'],'bird':['p','t','i','c','a'],'cat':['k','o','sh','k','a'],'dog':['s','a','b','a','k','a'],'happy':['sh','ch','a','s','l','i','v','y'],'house':['d','o','m'],'read':['ch','i','t','a','j'],'write':['p','i','sh','i'],'tree':['d','e','r','e','v','o'],'visual':['v','i','z','u','a','l','n','y'],'wow':['u','x','t','y']}

def sha256(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def scan(root):
 rows=[]
 for label in CANON:
  d=Path(root)/label
  if not d.is_dir():raise SystemExit(f'missing label directory {d}')
  for fn in sorted(os.listdir(d)):
   if not fn.endswith('.wav'):continue
   p=d/fn
   with wave.open(str(p),'rb') as w:
    rate,ch,width,frames=w.getframerate(),w.getnchannels(),w.getsampwidth(),w.getnframes()
   rows.append({'id':f'{label}/{fn[:-4]}','label':label,'text':RU[label],'phonemes':PHONEMES[label],'path':str(p),'sha256':sha256(p),'bytes':p.stat().st_size,'sample_rate':rate,'channels':ch,'sample_width':width,'frames':frames,'duration':frames/rate,'timestamp':fn[:-4],'license':'CC-BY-4.0','source':'artur-muratov/multilingual-speech-commands-3lang-raw','source_revision':'0a1e90d8c6783dc5376ecc9089d32dd75f44ed99','upstream':'IS2AI Multilingual Speech Commands Dataset raw Russian subset'})
 rows.sort(key=lambda x:x['timestamp'])
 # The raw archive exposes recording timestamps, not speaker IDs. Contiguous
 # time blocks are a conservative recording-session proxy, not proof of speaker identity.
 sess=0;last=None
 for x in rows:
  dt=datetime.datetime.strptime(x['timestamp'],'%Y-%m-%d-%H-%M-%S')
  if last is not None and (dt-last).total_seconds()>300:sess+=1
  x['session_proxy']=sess;x['datetime']=dt.isoformat();last=dt
 # deterministic session-proxy split seed; every complete session contains broad label coverage
 sessions=sorted({x['session_proxy'] for x in rows})
 import random
 random.Random(1234).shuffle(sessions)
 train=set(sessions[:int(.6*len(sessions))]);validation=set(sessions[int(.6*len(sessions)):int(.8*len(sessions))]);heldout=set(sessions[int(.8*len(sessions)):])
 for x in rows:
  x['split']='train' if x['session_proxy'] in train else 'validation' if x['session_proxy'] in validation else 'heldout'
 return rows

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',default='/tmp/msc-raw/ru');ap.add_argument('--out',default=str(OUT));a=ap.parse_args()
 rows=scan(a.root);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 mp=out/'msc-ru-manifest.jsonl'
 with open(mp,'w') as f:
  for x in rows:f.write(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n')
 digest=hashlib.sha256(mp.read_bytes()).hexdigest();(out/'msc-ru-manifest.sha256').write_text(digest+'  msc-ru-manifest.jsonl\n')
 counts={}
 for x in rows:counts[x['split']]=counts.get(x['split'],0)+1
 summary={'rows':len(rows),'labels':len(set(x['label'] for x in rows)),'session_proxies':len(set(x['session_proxy'] for x in rows)),'split_rows':counts,'split_session_proxies':{s:len({x['session_proxy'] for x in rows if x['split']==s}) for s in sorted(counts)},'license':'CC-BY-4.0','speaker_metadata':'absent in raw redistribution; session_proxy is timestamp-contiguity inference, not verified speaker identity','manifest_sha256':digest,'canonical_order':CANON,'russian_text':RU,'phoneme_note':'broad orthography-inspired phoneme-like tokens for finite-lexicon inspection; not a validated phonetic transcription standard','format':'all files verified mono PCM16 WAV at 16 kHz when verify passes'}
 bad=[x['id'] for x in rows if x['sample_rate']!=16000 or x['channels']!=1 or x['sample_width']!=2]
 summary['format_verify']='pass' if not bad else {'bad':bad[:10],'count':len(bad)}
 (out/'msc-ru-provenance.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
 print(json.dumps({'rows':len(rows),'manifest':str(mp),'sha256':digest,'format_verify':summary['format_verify']},ensure_ascii=False))
if __name__=='__main__':main()
