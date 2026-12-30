#!/usr/bin/env python3
"""Measure local native UI startup/idle resources and bridge model-load/idle resources.

UI timings are measured on the local X11 desktop; no microphone or network is used.
"""
import argparse,json,os,re,subprocess,tempfile,threading,time
from pathlib import Path

def procstat(pid):
 try:
  st=Path(f'/proc/{pid}/status').read_text(); sp=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
  def val(k):
   m=re.search(rf'^{k}:\s*(\d+)',st,re.M); return int(m.group(1)) if m else 0
  return {'rss_kib':val('VmRSS'),'threads':val('Threads'),'ticks':int(sp[11])+int(sp[12])}
 except Exception: return {'rss_kib':0,'threads':0,'ticks':0}

def xdotool(*args,check=False):
 return subprocess.run(['/opt/.devin/package/custom_binaries/xdotool',*map(str,args)],env={**os.environ,'DISPLAY':os.environ.get('DISPLAY',':0')},text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=check)

def measure_ui(binary,outdir):
 config=tempfile.mkdtemp(prefix='tiny-startup-config-')
 env={**os.environ,'XDG_CONFIG_HOME':config}
 preexisting=set(xdotool('search','--name','^Tiny$').stdout.split())
 t0=time.time(); p=subprocess.Popen([str(Path(binary).resolve())],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True,env=env)
 startup=None
 while time.time()-t0<8:
  q=xdotool('search','--name','^Tiny$')
  ids=[x for x in q.stdout.split() if x not in preexisting]
  if ids:
   startup=time.time()-t0
   xdotool('windowactivate','--sync',ids[-1])
   break
  time.sleep(.02)
 rows=[]; base=procstat(p.pid); t1=time.time(); last=(time.time(),base['ticks'])
 while time.time()-t1<8:
  time.sleep(.5); cur=procstat(p.pid); now=time.time()
  dt=now-last[0]; dj=cur['ticks']-last[1]; hz=os.sysconf('SC_CLK_TCK')
  rows.append({'wall':now-t1,'rss_kib':cur['rss_kib'],'threads':cur['threads'],'cpu_percent':dj/hz/dt*100 if dt else 0})
  last=(now,cur['ticks'])
 xdotool('key','ctrl+q')
 time.sleep(.4)
 if p.poll() is None: p.terminate()
 try: _,err=p.communicate(timeout=2)
 except Exception: err=''; p.kill()
 cpus=sorted(r['cpu_percent'] for r in rows)
 return {'preexisting_tiny_windows':len(preexisting),'startup_to_window_s':startup,'idle_cpu_percent_p50':cpus[len(cpus)//2] if cpus else 0,'idle_cpu_percent_p95':cpus[int((len(cpus)-1)*.95)] if cpus else 0,'idle_rss_peak_kib':max([r['rss_kib'] for r in rows] or [0]),'idle_rss_end_kib':rows[-1]['rss_kib'] if rows else 0,'peak_threads':max([r['threads'] for r in rows] or [0]),'samples':rows,'stderr_tail':(err or '')[-500:]}

def measure_bridge(bridge,models):
 m=Path(models)
 p=subprocess.Popen([bridge],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)
 ev=[]
 def rd():
  for line in p.stdout:
   try: ev.append(json.loads(line))
   except Exception: pass
 threading.Thread(target=rd,daemon=True).start()
 sha={'model_sha256':'78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69','vad_sha256':'f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31','para_sha256':'0a1d94dd4580a67ba3a38946ff66681e2640bf02e411604410a12b6103896ac9'}
 cmd={'type':'load','model':str(m/'en-ru-uk.tzf'),'vad':str(m/'silero_vad.onnx'),'para':str(m/'tinypar.tpar'),'threads':4,**sha}
 t0=time.time(); p.stdin.write(json.dumps(cmd)+'\n'); p.stdin.flush()
 while time.time()-t0<10 and not any(e.get('type')=='loaded' for e in ev): time.sleep(.005)
 load=time.time()-t0
 s0=procstat(p.pid); time.sleep(2); s1=procstat(p.pid)
 try: p.stdin.write('{"type":"shutdown"}\n'); p.stdin.flush(); p.stdin.close(); p.wait(timeout=3)
 except Exception: p.kill()
 return {'model_load_wall_s':load,'loaded':any(e.get('type')=='loaded' for e in ev),'rss_after_load_kib':s0['rss_kib'],'rss_after_2s_idle_kib':s1['rss_kib'],'threads_after_load':s1['threads'],'idle_ticks_delta_2s':s1['ticks']-s0['ticks']}

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--binary',default='./tiny'); ap.add_argument('--bridge',default='bridge/target/release/tiny-bridge'); ap.add_argument('--models',default='models'); ap.add_argument('--out',required=True); a=ap.parse_args()
 out={'simulated_input':False,'not_microphone':True,'ui':measure_ui(a.binary,a.out),'bridge':measure_bridge(a.bridge,a.models)}
 Path(a.out).parent.mkdir(parents=True,exist_ok=True); Path(a.out).write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps({'ui_startup_to_window_s':out['ui']['startup_to_window_s'],'ui_idle_cpu_p50':out['ui']['idle_cpu_percent_p50'],'ui_idle_rss_peak_kib':out['ui']['idle_rss_peak_kib'],'bridge_model_load_wall_s':out['bridge']['model_load_wall_s'],'bridge_rss_after_load_kib':out['bridge']['rss_after_load_kib']},indent=2))
if __name__=='__main__': main()
