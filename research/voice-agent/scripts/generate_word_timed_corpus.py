#!/usr/bin/env python3
"""Generate a deterministic word-timed synthetic Russian latency corpus.

Every word is synthesized separately, amplitude-trimmed, and concatenated with a fixed
silence gap. This sacrifices natural coarticulation but gives exact constructed word
boundaries for onset/end latency measurements. It is not natural human fast speech and
not whisper. Audio stays local; the manifest/scripts/results are the reproducible evidence.
"""
import argparse,concurrent.futures,hashlib,json,os,platform,re,struct,subprocess,wave
from pathlib import Path

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def run(cmd,input_bytes=None):
 subprocess.run(cmd,input=input_bytes,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)

def read_wav(path):
 with wave.open(str(path),'rb') as w:
  assert w.getnchannels()==1 and w.getsampwidth()==2 and w.getframerate()==16000
  b=w.readframes(w.getnframes())
 return list(struct.unpack('<%dh'%(len(b)//2),b))

def write_wav(path,samples):
 path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
 with wave.open(str(path),'wb') as w:
  w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
  w.writeframes(struct.pack('<%dh'%len(samples),*samples))

def trim(samples):
 peak=max([abs(x) for x in samples] or [0])
 if peak<20: return []
 thr=max(40,int(peak*0.025)); pad=320 # exact 20 ms padding retained in constructed boundaries
 inds=[i for i,x in enumerate(samples) if abs(x)>=thr]
 if not inds: return []
 a=max(0,inds[0]-pad); z=min(len(samples),inds[-1]+pad+1)
 return samples[a:z]

def synth_one(job):
 word,wd,voice_dir=job
 wd.mkdir(parents=True,exist_ok=True)
 base=wd/'base.wav'; conv=wd/'16k.wav'
 if not base.exists(): run(['piper','-m',str(voice_dir/'ru_RU-dmitri-medium.onnx'),'-c',str(voice_dir/'ru_RU-dmitri-medium.onnx.json'),'-f',str(base)],word.encode())
 if not conv.exists(): run(['ffmpeg','-y','-v','error','-i',str(base),'-ar','16000','-ac','1','-sample_fmt','s16',str(conv)])
 return word,trim(read_wav(conv))

def norm_words(text):
 return re.findall(r"[0-9A-Za-zА-Яа-яЁё]+(?:[-'][0-9A-Za-zА-Яа-яЁё]+)?",text.lower().replace('ё','е'))

def scripts():
 return [
  ('rapid conversational','Слушай, нам срочно нужно проверить сумму 486 рублей и закрыть задачу до 7 вечера.'),
  ('rapid conversational','Давай быстро уточним у Никиты Волкова, почему платёж на 2300 рублей ещё не подтверждён.'),
  ('proper names','Ася Морозова сказала, что Nokia и WiFi работают лучше после обновления.'),
  ('proper names','Игорь Юнусов сравнил Samsung Galaxy, MacBook и Microsoft Surface во время обзора.'),
  ('code switch','Ну короче, этот ticket нужно закрыть до пятницы, потом спокойно сделать deploy.'),
  ('code switch','Проверь pull request, добавь unit test и напиши короткий release note.'),
  ('digits money dates','5 марта 2027 года платёж составит 1205 рублей 40 копеек.'),
  ('digits money dates','Запиши телефон 8 900 123 45 67 и встречу в 14:30.'),
  ('tongue twister','На дворе трава, на траве дрова, не руби дрова на траве двора.'),
  ('quiet onset','Так, сразу в начале записи назови номер 137 и не теряй первое слово.'),
  ('rapid conversational','Нужно сегодня созвониться с Марией Ким, сверить 125 позиций и отправить накладную.'),
  ('proper names','Елена Соколова передала письмо Владимиру Акимову из Казани без ошибок.'),
 ]

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--out',default='/tmp/tiny-wordtimed-corpus'); ap.add_argument('--voice-dir',default='/tmp/piper-voices'); ap.add_argument('--workers',type=int,default=4); a=ap.parse_args()
 out=Path(a.out); audio=out/'audio'; words_dir=out/'words'; audio.mkdir(parents=True,exist_ok=True); words_dir.mkdir(parents=True,exist_ok=True)
 voice_dir=Path(a.voice_dir)
 items=scripts()
 unique=sorted({w for _,ref in items for w in norm_words(ref)})
 jobs=[]
 for w in unique:
  safe=re.sub(r'[^0-9A-Za-zА-Яа-яЁё]+','_',w)
  jobs.append((w,words_dir/safe,voice_dir))
 with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
  word_audio=dict(ex.map(synth_one,jobs,chunksize=1))
 rows=[]; sr=16000; gap=int(.070*sr)
 for ix,(bucket,ref) in enumerate(items):
  split='dev' if ix%3!=2 else 'heldout'
  tokens=norm_words(ref); samples=[]; times=[]; pos=0
  for w in tokens:
   seg=word_audio.get(w,[])
   if not seg: continue
   start=pos/sr; samples.extend(seg); pos+=len(seg); end=pos/sr
   times.append({'word':w,'start':round(start,6),'end':round(end,6)})
   samples.extend([0]*gap); pos+=gap
  wid=f'wt-ru-{ix:02d}-isolated100'; path=audio/(wid+'.wav'); write_wav(path,samples)
  rows.append({'id':wid,'path':str(path),'lang':'ru','ref':ref,'bucket':bucket,'variant':'isolated-word-gap70','split':split,'synthetic':True,'human_whisper':False,'word_timing':'exact constructed boundaries after deterministic amplitude trim and 20ms padding; isolated words lack natural coarticulation','word_times':times,'duration':round(len(samples)/sr,3)})
  # Digital tempo stress: scale both audio and constructed timings exactly.
  fast=audio/(wid+'-fast140.wav')
  if not fast.exists(): run(['ffmpeg','-y','-v','error','-i',str(path),'-af','atempo=1.4','-ar','16000','-ac','1',str(fast)])
  ft=[{'word':x['word'],'start':round(x['start']/1.4,6),'end':round(x['end']/1.4,6)} for x in times]
  rows.append({'id':wid+'-fast140','path':str(fast),'lang':'ru','ref':ref,'bucket':bucket,'variant':'isolated-word-fast140','split':split,'synthetic':True,'human_whisper':False,'speed_perturbation':True,'word_timing':'exactly scaled constructed boundaries after atempo=1.4; digital stress, not natural fast speech','word_times':ft,'duration':round(len(samples)/sr/1.4,3)})
 for r in rows: r['sha256']=sha(r['path'])
 manifest=out/'manifest.jsonl'; text=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in rows); manifest.write_text(text)
 digest=hashlib.sha256(text.encode()).hexdigest(); (out/'manifest.sha256').write_text(digest+'  manifest.jsonl\n')
 prov={'generator':'research/voice-agent/scripts/generate_word_timed_corpus.py','manifest_sha256':digest,'rows':len(rows),'speech':'100% synthetic Piper TTS isolated-word concatenation; no human speech; no human fast-speech or whisper claim','limitations':'isolated words lack coarticulation and prosody; exactness refers to constructed audio boundaries after deterministic trimming, not linguistic human annotation','environment':{'platform':platform.platform(),'python':platform.python_version()}}
 (out/'PROVENANCE.json').write_text(json.dumps(prov,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({'rows':len(rows),'manifest':str(manifest),'sha256':digest},indent=2))
if __name__=='__main__': main()
