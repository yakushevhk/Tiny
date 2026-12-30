#!/usr/bin/env python3
"""Realtime-paced local Vosk streaming reference on the same synthetic fixtures.

Availability/quality differ from Tiny: the locally installed reference is
vosk-model-small-ru-0.22, lowercase/no punctuation, not a claim about all Vosk models.
"""
import argparse,json,os,subprocess,time
from pathlib import Path
try:
 from vosk import Model,KaldiRecognizer
except Exception as e:
 raise SystemExit(f'vosk unavailable: {e}')
# Same Unicode/punctuation-insensitive normalization as scripts/benchmark_file.py;
# keep this script independently runnable from any cwd.
import re,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'scripts'))
try:
 from benchmark_file import words as metric_words
except Exception:
 metric_words=lambda s: re.findall(r"[0-9A-Za-zА-Яа-яЁё]+(?:[-'][0-9A-Za-zА-Яа-яЁё]+)?",s.lower().replace('ё','е'))

def manifest_onset(row):
    # Trimmed latency fixtures retain 100 ms pre-roll. `speech_onset_before_trim_s`
    # is in the untrimmed source and `trimmed_leading_padding_s` is the removed prefix,
    # so their difference is the onset in the trimmed input. Untrimmed inputs fall back
    # to speech_onset_s/zero.
    if 'speech_onset_before_trim_s' in row:
        return max(0.0,row.get('speech_onset_before_trim_s',0.0)-row.get('trimmed_leading_padding_s',0.0))
    return row.get('speech_onset_s',0.0)

def lev(a,b):
 if len(a)<len(b): a,b=b,a
 prev=list(range(len(b)+1))
 for i,x in enumerate(a,1):
  cur=[i]
  for j,y in enumerate(b,1): cur.append(min(prev[j]+1,cur[-1]+1,prev[j-1]+(x!=y)))
  prev=cur
 return prev[-1]

def pcm16(path):
 return subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-f','s16le','-ac','1','-ar','16000','-'],timeout=15)

def pct(xs,p):
 xs=sorted(xs)
 if not xs: return 0
 k=(len(xs)-1)*p/100; lo=int(k); hi=min(len(xs)-1,lo+1); f=k-lo
 return xs[lo]*(1-f)+xs[hi]*f

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('manifest'); ap.add_argument('--model',default='/tmp/vosk-models/vosk-model-small-ru-0.22'); ap.add_argument('--out',required=True); ap.add_argument('--split',default='dev'); ap.add_argument('--limit',type=int,default=10); a=ap.parse_args()
 rows=[json.loads(x) for x in open(a.manifest,encoding='utf8')]
 if a.split!='all': rows=[r for r in rows if r.get('split')==a.split]
 if a.limit and len(rows)>a.limit:
  step=max(1,len(rows)//a.limit); rows=rows[::step][:a.limit]
 else: rows=rows[:a.limit] if a.limit else rows
 model=Model(a.model)
 results=[]
 for ix,row in enumerate(rows,1):
  data=pcm16(row['path']); chunk=640 # 20 ms at 16 kHz s16 mono
  rec=KaldiRecognizer(model,16000)
  t0=time.time(); first=None; final=''; partials=0; partial_hist=[]
  for pos in range(0,len(data),chunk):
   target=t0+(pos/chunk)*0.02
   delay=target-time.time()
   if delay>0: time.sleep(delay)
   rec.AcceptWaveform(data[pos:pos+chunk])
   try: part=json.loads(rec.PartialResult()).get('partial','')
   except Exception: part=''
   if part:
    partials+=1
    now=time.time()-t0
    partial_hist.append((now,part))
    if first is None: first=(now,part)
  final=json.loads(rec.FinalResult()).get('text','')
  end=time.time(); fw=metric_words(final)
  stable_word_time=None
  for ix,(ts,text) in enumerate(partial_hist):
   pw=metric_words(text)
   if pw and fw and pw[0]==fw[0] and all((not q) or q[0]==fw[0] for _,q in partial_hist[ix+1:]):
    stable_word_time=ts; break
  rw=metric_words(row.get('ref','')); hw=metric_words(final)
  results.append({'id':row['id'],'variant':row.get('variant',''),'duration':len(data)/32000,'ref':row.get('ref',''),'hyp':final,'wer':lev(rw,hw)/max(1,len(rw)),'ttfp':first[0] if first else 0,'ttfp_after_onset':max(0,first[0]-manifest_onset(row)) if first else 0,'ttfsw':stable_word_time or 0,'ttfsw_after_onset':max(0,stable_word_time-manifest_onset(row)) if stable_word_time else 0,'ttfa':end-t0-len(data)/32000,'wall':end-t0,'partials':partials,'simulated_input':True,'not_microphone':True,'engine':'vosk-model-small-ru-0.22','engine_note':'local small Russian Vosk; lowercase/no punctuation; availability/quality differ from Tiny'})
  print(f'{ix}/{len(rows)}')
 out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
 out.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in results))
 summary={'engine':'vosk-model-small-ru-0.22','engine_version':'vosk python local / model 0.22','license':'Apache-2.0 per public Vosk model table','availability_note':'small local reference only; not a claim about other Vosk models or all streaming ASR','rows':len(results),'wer':sum(r['wer'] for r in results)/max(1,len(results)),'ttfp_p50':pct([r['ttfp'] for r in results if r['ttfp']],50),'ttfp_p95':pct([r['ttfp'] for r in results if r['ttfp']],95),'ttfp_onset_p50':pct([r['ttfp_after_onset'] for r in results if r['ttfp_after_onset']],50),'ttfp_onset_p95':pct([r['ttfp_after_onset'] for r in results if r['ttfp_after_onset']],95),'ttfsw_onset_p50':pct([r['ttfsw_after_onset'] for r in results if r.get('ttfsw_after_onset')],50),'ttfsw_onset_p95':pct([r['ttfsw_after_onset'] for r in results if r.get('ttfsw_after_onset')],95),'ttfsw_coverage':sum(bool(r.get('ttfsw_after_onset')) for r in results),'ttfa_p50':pct([r['ttfa'] for r in results],50),'ttfa_p95':pct([r['ttfa'] for r in results],95)}
 Path(str(out)+'.summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
