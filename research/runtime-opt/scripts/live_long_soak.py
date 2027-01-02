#!/usr/bin/env python3
"""Realtime-injected multi-minute live soak through tiny-bridge (not a microphone)."""
import argparse,json,os,re,subprocess,threading,time
from pathlib import Path
MODEL_SHA='78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69'
VAD_SHA='f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31'
PARA_SHA='0a1d94dd4580a67ba3a38946ff66681e2640bf02e411604410a12b6103896ac9'
def stat(pid):
 try:
  st=Path(f'/proc/{pid}/status').read_text(); sp=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
  def val(k):
   m=re.search(rf'^{k}:\s*(\d+)',st,re.M); return int(m.group(1)) if m else 0
  return {'rss_kib':val('VmRSS'),'threads':val('Threads'),'ticks':int(sp[11])+int(sp[12])}
 except Exception: return {'rss_kib':0,'threads':0,'ticks':0}
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('audio'); ap.add_argument('--out',required=True); ap.add_argument('--low-cpu',action='store_true'); ap.add_argument('--threads',type=int,default=4); ap.add_argument('--redecode-onset-ms',type=int,default=0); ap.add_argument('--redecode-refresh-ms',type=int,default=0); ap.add_argument('--redecode-backoff-ms',type=int,default=0); ap.add_argument('--redecode-warmup-ms',type=int,default=0); ap.add_argument('--final-beam',type=int,default=0); a=ap.parse_args()
 p=subprocess.Popen(['bridge/target/release/tiny-bridge'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)
 ev=[]; err=[]
 def readout():
  for line in p.stdout:
   try:
    x=json.loads(line); x['_t']=time.time(); ev.append(x)
   except Exception: pass
 threading.Thread(target=readout,daemon=True).start(); threading.Thread(target=lambda: err.extend(p.stderr.readlines()),daemon=True).start()
 def send(x): p.stdin.write(json.dumps(x,separators=(',',':'))+'\n'); p.stdin.flush()
 def wait(pred,timeout=30):
  end=time.time()+timeout
  while time.time()<end:
   got=[e for e in ev if pred(e)]
   if got: return got[-1]
   time.sleep(.01)
 m=Path('models'); send({'type':'load','model':str(m/'en-ru-uk.tzf'),'vad':str(m/'silero_vad.onnx'),'para':str(m/'tinypar.tpar'),'model_sha256':MODEL_SHA,'vad_sha256':VAD_SHA,'para_sha256':PARA_SHA,'threads':a.threads})
 if not wait(lambda e:e.get('type')=='loaded',20): raise SystemExit('load failed')
 before=stat(p.pid); t0=time.time(); samples=[]
 send({'type':'live_start','request':1,'device':'injectrt:'+str(Path(a.audio).resolve()),'lang':'ru','beam':4,'low_cpu':a.low_cpu,'hotwords':[],'redecode_onset_ms':a.redecode_onset_ms,'redecode_refresh_ms':a.redecode_refresh_ms,'redecode_backoff_ms':a.redecode_backoff_ms,'redecode_warmup_ms':a.redecode_warmup_ms,'final_beam':a.final_beam})
 while not wait(lambda e:e.get('type')=='done' and e.get('request')==1,0.05):
  x=stat(p.pid); x['wall']=time.time()-t0; samples.append(x); time.sleep(.5)
 done=wait(lambda e:e.get('type')=='done' and e.get('request')==1,5)
 after=stat(p.pid)
 try: send({'type':'shutdown'}); p.stdin.close(); p.wait(timeout=4)
 except Exception: p.kill()
 wall=time.time()-t0; hz=os.sysconf('SC_CLK_TCK'); cpu=(after['ticks']-before['ticks'])/hz
 eou=[e for e in ev if e.get('type')=='eou']
 out={'audio':str(Path(a.audio).resolve()),'low_cpu':a.low_cpu,'redecode_onset_ms':a.redecode_onset_ms,'redecode_refresh_ms':a.redecode_refresh_ms,'redecode_backoff_ms':a.redecode_backoff_ms,'redecode_warmup_ms':a.redecode_warmup_ms,'final_beam':a.final_beam,'simulated_input':True,'not_microphone':True,'wall_s':wall,'done':done,'audio_s':(done or {}).get('audio'),'cpu_s':cpu,'cpu_percent_avg':cpu/wall*100 if wall else 0,'peak_rss_kib':max([x['rss_kib'] for x in samples] or [after['rss_kib']]),'end_rss_kib':after['rss_kib'],'peak_threads':max([x['threads'] for x in samples] or [after['threads']]),'partial_events':sum(e.get('type')=='partial' for e in ev),'commit_events':sum(e.get('type')=='commit' for e in ev),'replace_events':sum(e.get('type')=='replace' for e in ev),'eou_events':len(eou),'overflow_events':sum(e.get('type')=='overflow' for e in ev),'stderr':''.join(err),'samples':samples[::20]}
 Path(a.out).parent.mkdir(parents=True,exist_ok=True); Path(a.out).write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps({k:out[k] for k in ['wall_s','audio_s','cpu_s','cpu_percent_avg','peak_rss_kib','end_rss_kib','partial_events','commit_events','overflow_events']},indent=2))
if __name__=='__main__': main()
