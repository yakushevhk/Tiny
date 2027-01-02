#!/usr/bin/env python3
"""End-to-end local voice-to-mock-agent UI smoke test.

This drives the real native Blood window on X11 with synthetic injected audio.
It is not microphone evidence and does not contact any real agent or network service.
"""
import argparse,json,os,re,shutil,signal,subprocess,tempfile,time
from pathlib import Path

def sh(cmd,check=True,**kw):
 return subprocess.run(cmd,check=check,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,**kw)

def xdo(*args,check=True):
 return sh(['/opt/.devin/package/custom_binaries/xdotool',*map(str,args)],check=check,env={**os.environ,'DISPLAY':os.environ.get('DISPLAY',':0')})

def window_id(timeout=8):
 end=time.time()+timeout
 while time.time()<end:
  p=xdo('search','--name','^Tiny$',check=False)
  ids=[x for x in p.stdout.split() if x.strip()]
  if ids: return ids[-1]
  time.sleep(.1)
 raise RuntimeError('Tiny window not found')

def wait_file(path,timeout=6):
 end=time.time()+timeout
 while time.time()<end:
  if Path(path).exists() and Path(path).stat().st_size: return True
  time.sleep(.05)
 return False

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--binary',default='./tiny'); ap.add_argument('--fixture',default='fixtures/piper-ru-digits.opus'); ap.add_argument('--out',default='/tmp/voice-agent-e2e'); ap.add_argument('--hold',type=float,default=3.0); a=ap.parse_args()
 out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
 config=Path(tempfile.mkdtemp(prefix='tiny-agent-e2e-config-'))
 env={**os.environ,'XDG_CONFIG_HOME':str(config),'TINY_LIVE_DEVICE':'injectrt:'+str(Path(a.fixture).resolve())}
 proc=subprocess.Popen([str(Path(a.binary).resolve())],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
 result={'simulated_input':True,'not_microphone':True,'mock_agent':True,'fixture':str(Path(a.fixture).resolve()),'steps':[]}
 try:
  wid=window_id(); result['window_id']=wid
  xdo('windowactivate','--sync',wid)
  time.sleep(.3)
  geom=xdo('getwindowgeometry',wid).stdout
  mx=re.search(r'Position:\s*(-?\d+),(-?\d+)',geom); wx,wy=int(mx.group(1)),int(mx.group(2))
  xdo('key','ctrl+3'); time.sleep(.25); result['steps'].append('agent_mode_key')
  # Hold/release the native push-to-talk control. The offset is the fixed livebar
  # PTT button in the current layout; input is a synthetic realtime-paced fixture.
  xdo('mousemove',wx+80,wy+265,'mousedown',1)
  result['steps'].append('ptt_down')
  time.sleep(a.hold)
  xdo('mouseup',1)
  result['steps'].append('ptt_up')
  time.sleep(2.0)
  log=config/'tiny/agent/mock-agent.jsonl'
  result['no_automatic_send']=not log.exists()
  xdo('key','ctrl+shift+Return'); time.sleep(.35)
  result['review_alone_no_send']=not log.exists()
  shot1=out/'confirm-state.png'
  subprocess.run(['import','-window','root',str(shot1)],env={**os.environ,'DISPLAY':os.environ.get('DISPLAY',':0')},stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
  xdo('key','ctrl+shift+s'); time.sleep(.8)
  shot2=out/'sent-state.png'
  subprocess.run(['import','-window','root',str(shot2)],env={**os.environ,'DISPLAY':os.environ.get('DISPLAY',':0')},stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
  xdo('key','ctrl+t'); time.sleep(.4)
  shot3=out/'sent-state-white.png'
  subprocess.run(['import','-window','root',str(shot3)],env={**os.environ,'DISPLAY':os.environ.get('DISPLAY',':0')},stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
  xdo('key','ctrl+o'); time.sleep(.5)
  shot4=out/'compact-status-white.png'
  subprocess.run(['import','-window','root',str(shot4)],env={**os.environ,'DISPLAY':os.environ.get('DISPLAY',':0')},stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
  ok=wait_file(log,4)
  records=[]
  if log.exists(): records=[json.loads(x) for x in log.read_text().splitlines() if x.strip()]
  st=log.stat() if log.exists() else None
  dirst=(config/'tiny/agent').stat() if (config/'tiny/agent').exists() else None
  result.update({'send_log_exists':bool(log.exists()),'send_records':len(records),'schema_ok':len(records)==1 and records[0].get('type')=='agent_send' and bool(records[0].get('text','').strip()),'record':records[-1] if records else None,'log_mode':oct(st.st_mode & 0o777) if st else None,'dir_mode':oct(dirst.st_mode & 0o777) if dirst else None,'screenshots':[str(shot1),str(shot2),str(shot3),str(shot4)]})
  result['pass']=bool(result['no_automatic_send'] and result.get('review_alone_no_send') and result['schema_ok'] and result['log_mode']=='0o600' and result['dir_mode']=='0o700')
 finally:
  try: xdo('key','ctrl+q',check=False); time.sleep(.3)
  except Exception: pass
  if proc.poll() is None:
   proc.terminate()
   try: proc.wait(timeout=2)
   except subprocess.TimeoutExpired: proc.kill(); proc.wait()
  try:
   so,se=proc.communicate(timeout=1)
  except Exception: so,se='',''
  result['ui_stderr_tail']=(se or '')[-1000:]
  result['config_dir']=str(config)
 (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(result,ensure_ascii=False,indent=2))
 raise SystemExit(0 if result.get('pass') else 1)
if __name__=='__main__': main()
