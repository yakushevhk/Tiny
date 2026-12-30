#!/usr/bin/env python3
"""Create transparently pre-roll-trimmed synthetic voice-command latency fixtures.

The source robustness corpus contains TTS leading padding. For push-to-talk command
latency, this script removes padding up to 100 ms before the adaptively detected
acoustic onset. It does not hide the untrimmed measurement and is not human speech.
"""
import argparse,hashlib,json,subprocess
from pathlib import Path

def onset(path):
 import numpy as np
 raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-f','f32le','-ac','1','-ar','16000','-'])
 x=np.frombuffer(raw,dtype=np.float32); win=320; n=len(x)//win
 if n<=0: return 0.0
 r=np.sqrt((x[:n*win].reshape(n,win)**2).mean(1))
 base=float(np.median(r[:min(10,len(r))])); peak=float(r.max())
 th=max(peak*.05,base*3,1e-4)
 return float(int(np.argmax(r>th))*win/16000) if np.any(r>th) else 0.0

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('manifest'); ap.add_argument('--out',required=True); a=ap.parse_args()
 out=Path(a.out); audio=out.parent/(out.stem+'-audio'); audio.mkdir(parents=True,exist_ok=True)
 rows=[]
 for line in open(a.manifest,encoding='utf8'):
  r=json.loads(line); src=Path(r['path']); on=onset(src); start=max(0.0,on-0.1)
  dst=audio/(r['id']+'.wav')
  subprocess.run(['ffmpeg','-y','-v','error','-ss',f'{start:.3f}','-i',str(src),'-ar','16000','-ac','1',str(dst)],check=True)
  q=dict(r); q['path']=str(dst); q['duration']=max(0.1,float(r.get('duration',0))-start); q['trimmed_leading_padding_s']=start; q['speech_onset_before_trim_s']=on; q['trimmed_voice_command_fixture']=True
  rows.append(q)
 text=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
 out.write_text(text)
 prov={'source_manifest':a.manifest,'rows':len(rows),'sha256':hashlib.sha256(text.encode()).hexdigest(),'pre_roll_retained_ms':100,'speech':'100% synthetic Piper TTS with digital perturbations; no human whisper/fast-speech claim','purpose':'push-to-talk voice-command latency without unrelated TTS leading padding'}
 (out.parent/'trimmed-latency-manifest-provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
 print(json.dumps(prov,indent=2))
if __name__=='__main__': main()
