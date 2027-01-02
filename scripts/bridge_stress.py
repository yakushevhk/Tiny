#!/usr/bin/env python3
"""Black-box stress checks for malformed inputs, silence hallucination, cancellation and repeated jobs."""
import argparse, atexit, json, os, re, subprocess, threading, time
from pathlib import Path

MODEL_SHA = "78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69"
VAD_SHA = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"
PARA_SHA = "0a1d94dd4580a67ba3a38946ff66681e2640bf02e411604410a12b6103896ac9"

def run(cmd):
 subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)

def make_inputs(d):
 d=Path(d); d.mkdir(parents=True,exist_ok=True)
 silence=d/'silence.wav'; noise=d/'noise.wav'; bad=d/'garbage.wav'; unk=d/'audio.bin'; trunc=d/'truncated.wav'
 if not silence.exists(): run(['ffmpeg','-y','-v','error','-f','lavfi','-i','anullsrc=r=16000:cl=mono','-t','3',str(silence)])
 if not noise.exists(): run(['ffmpeg','-y','-v','error','-f','lavfi','-i','anoisesrc=color=white:amplitude=0.2:seed=3','-t','3','-ar','16000','-ac','1',str(noise)])
 bad.write_bytes(os.urandom(8192)); unk.write_bytes(b'not audio')
 data=silence.read_bytes(); trunc.write_bytes(data[:max(44,len(data)//3)])
 return silence,noise,bad,unk,trunc

def start(bridge):
 p=subprocess.Popen([bridge],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)
 def cleanup_bridge():
  if p.poll() is not None: return
  try:
   p.stdin.write('{"type":"shutdown"}\n'); p.stdin.flush(); p.stdin.close()
  except Exception: pass
  try: p.wait(timeout=2)
  except Exception:
   try: p.kill(); p.wait(timeout=2)
   except Exception: pass
 atexit.register(cleanup_bridge)
 ev=[]; err=[]
 def rderr(): err.extend(p.stderr.readlines())
 threading.Thread(target=rderr,daemon=True).start()
 def rdout():
  for line in p.stdout:
   try: ev.append(json.loads(line))
   except Exception: pass
 threading.Thread(target=rdout,daemon=True).start()
 return p,ev,err

def send(p,x): p.stdin.write(json.dumps(x,separators=(',',':'))+'\n'); p.stdin.flush()
def wait(ev,pred,timeout=15):
 end=time.time()+timeout
 while time.time()<end:
  got=[e for e in ev if pred(e)]
  if got: return got[-1]
  time.sleep(.01)
 return None

def wait_done(ev,request,timeout=15):
 end=time.time()+timeout
 done=None; started=None
 while time.time()<end:
  ss=[e for e in ev if e.get('type')=='started' and e.get('request')==request]
  if ss: started=ss[-1]
  ds=[e for e in ev if e.get('type')=='done' and e.get('request')==request]
  if ds: return ds[-1],started
  time.sleep(.01)
 return done,started

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--bridge',default='bridge/target/release/tiny-bridge'); ap.add_argument('--models',default='models'); ap.add_argument('--speech',default='fixtures/piper-ru-digits.opus'); ap.add_argument('--work',default='/tmp/tiny-stress'); a=ap.parse_args()
 silence,noise,bad,unk,trunc=make_inputs(a.work)
 longp=Path(a.work)/"long-speech.opus"
 if not longp.exists():
  lst=Path(a.work)/"concat.txt"; lst.write_text(("file '"+str(Path(a.speech).resolve())+"'\n" )*30)
  try: run(["ffmpeg","-y","-v","error","-f","concat","-safe","0","-i",str(lst),"-c","copy",str(longp)])
  except Exception: longp=Path(a.speech)
 speech_tail=Path(a.work)/"speech-tail-silence.wav"
 if not speech_tail.exists():
  run(["ffmpeg","-y","-v","error","-i",str(Path(a.speech).resolve()),"-af","apad=pad_dur=2","-t","4.4","-ar","16000","-ac","1",str(speech_tail)])
 speech_gap=Path(a.work)/"speech-gap-speech-brief.wav"
 if not speech_gap.exists():
  sp=str(Path(a.speech).resolve())
  run(["ffmpeg","-y","-v","error","-i",sp,"-f","lavfi","-i","anullsrc=r=16000:cl=mono","-i",sp,"-filter_complex","[0:a]aresample=16000,aformat=sample_fmts=fltp:channel_layouts=mono[a];[1:a]atrim=duration=0.2,asetpts=PTS-STARTPTS[s];[2:a]aresample=16000,aformat=sample_fmts=fltp:channel_layouts=mono[b];[a][s][b]concat=n=3:v=0:a=1[out]","-map","[out]","-ar","16000","-ac","1",str(speech_gap)])
 p,ev,err=start(a.bridge)
 def req(x): send(p,x)
 m=Path(a.models)
 req({'type':'load','model':str(m/'en-ru-uk.tzf'),'vad':str(m/'silero_vad.onnx'),'para':str(m/'tinypar.tpar'),'model_sha256':MODEL_SHA,'vad_sha256':VAD_SHA,'para_sha256':PARA_SHA,'threads':4,'vad_on':0.08,'vad_off':0.04})
 if not wait(ev,lambda e:e.get('type')=='loaded'): raise SystemExit('load failed')
 checks={}
 # silence/non-speech hallucination
 for ix,(name,path) in enumerate([('silence',silence),('white_noise',noise)],1):
  req({'type':'file','request':ix,'path':str(path),'lang':'ru','beam':4})
  d=wait(ev,lambda e,i=ix:e.get('type')=='done' and e.get('request')==i)
  commits=[e for e in ev if e.get('type')=='commit' and e.get('request')==ix]
  nwords=sum(len(e.get('words',[])) for e in commits)
  checks[name]={'pass':bool(d) and nwords==0,'words':nwords,'done':bool(d)}
 # malformed and unknown formats
 for ix,(name,path) in enumerate([('garbage_wav',bad),('unknown_extension',unk),('truncated_wav',trunc)],10):
  req({'type':'file','request':ix,'path':str(path),'lang':'ru','beam':4})
  terminal=wait(ev,lambda e,i=ix:(e.get('type') in ('done','error') and e.get('request')==ix))
  checks[name]={'pass':bool(terminal and terminal.get('type')=='error'),'terminal':terminal}
 # corrupt model hash must fail before use
 req({'type':'load','model':str(m/'en-ru-uk.tzf'),'vad':str(m/'silero_vad.onnx'),'para':str(m/'tinypar.tpar'),'model_sha256':'0'*64,'vad_sha256':VAD_SHA,'para_sha256':PARA_SHA,'threads':4,'vad_on':0.08,'vad_off':0.04})
 badload=wait(ev,lambda e:e.get('type')=='error' and 'sha256' in e.get('message','').lower(),5)
 checks['corrupt_model_hash_rejected']={'pass':bool(badload),'terminal':badload}
 # queue/cancel: cancel one queued job, another must finish
 for ix in (20,21): req({'type':'file','request':ix,'path':str(longp),'lang':'ru','beam':4})
 req({'type':'cancel','request':20})
 d20=wait(ev,lambda e:e.get('type')=='done' and e.get('request')==20)
 d21=wait(ev,lambda e:e.get('type')=='done' and e.get('request')==21)
 checks['cancel_queue']={'pass':bool(d20 and d20.get('cancelled')) and bool(d21 and not d21.get('cancelled')),'cancelled':bool(d20 and d20.get('cancelled')),'survivor_done':bool(d21)}
 # unrelated hotword boost must not hallucinate its exact phrase
 hot=Path('fixtures/piper-ru-nokia.wav')
 if hot.exists():
  phrase='ZebraQuantumXylophone'
  req({'type':'file','request':40,'path':str(hot),'lang':'ru','beam':4,'hotwords':[phrase],'context_score':3.0})
  d40=wait(ev,lambda e:e.get('type')=='done' and e.get('request')==40)
  commits=[e for e in ev if e.get('type')=='commit' and e.get('request')==40]
  text=''.join(('' if w.get('join') else ' ')+w.get('text','') for e in commits for w in e.get('words',[])).strip()
  checks['hotword_no_hallucination']={'pass':bool(d40) and phrase not in text and 'Nokia' in text,'text':text}
 else:
  checks['hotword_no_hallucination']={'pass':False,'error':'fixture missing'}

 # Raw token logp is opt-in: present only when explicitly requested and never
 # represented as calibrated confidence.
 para=Path('fixtures/piper-ru-paragraphs.flac')
 if para.exists():
  req({'type':'file','request':41,'path':str(para),'lang':'ru','beam':4,'include_confidence':True})
  d41=wait(ev,lambda e:e.get('type')=='done' and e.get('request')==41,20)
  req({'type':'file','request':42,'path':str(para),'lang':'ru','beam':4})
  d42=wait(ev,lambda e:e.get('type')=='done' and e.get('request')==42,20)
  w41=[w for e in ev if e.get('request')==41 and e.get('type')=='commit' for w in e.get('words',[]) if w.get('text') not in ('\n','\n\n')]
  w42=[w for e in ev if e.get('request')==42 and e.get('type')=='commit' for w in e.get('words',[]) if w.get('text') not in ('\n','\n\n')]
  checks['token_logp_opt_in']={'pass':bool(d41 and d42 and w41 and w42 and all('token_logp' in w for w in w41) and all('token_logp' not in w for w in w42)),'requested_words':len(w41),'default_words':len(w42),'sample':w41[0].get('token_logp') if w41 else None,'calibrated':False}
 else:
  checks['token_logp_opt_in']={'pass':False,'error':'paragraph fixture missing'}

 # virtual ALSA null capture: not a microphone, but it exercises the real cpal
 # capture path, bounded-queue overflow handling, stop/flush and silence non-hallucination.
 req({'type':'devices','request':49})
 dev=wait(ev,lambda e:e.get('type')=='devices' and e.get('request')==49,5)
 has_null=any(d.get('id')=='alsa:null' for d in (dev or {}).get('devices',[]))
 if has_null:
  before=len(ev)
  req({'type':'live_start','request':50,'device':'alsa:null','lang':'ru','beam':4,'hotwords':[]})
  st=wait(ev,lambda e:e.get('type')=='started' and e.get('request')==50,8)
  time.sleep(1.0)
  req({'type':'live_stop','request':50})
  dn=wait(ev,lambda e:e.get('type')=='done' and e.get('request')==50,10)
  recent=ev[before:]
  commits=[e for e in recent if e.get('type')=='commit' and e.get('request')==50]
  levels=sum(1 for e in recent if e.get('type')=='level' and e.get('request')==50)
  checks['virtual_null_capture']={'pass':bool(st and dn and not dn.get('cancelled')) and len(commits)==0 and levels<100,'simulated_input':bool((st or {}).get('simulated_input')),'virtual_device':True,'not_microphone':True,'commits':len(commits),'level_events':levels,'overflow_seen':any(e.get('type')=='overflow' for e in recent),'done':bool(dn)}
 else:
  checks['virtual_null_capture']={'pass':True,'skipped':'alsa:null device unavailable in this environment','virtual_device':True,'not_microphone':True}

 # Injected-file pause/resume control: not a microphone. Chunks arriving while
 # paused are deliberately discarded, so recognized audio time must lag the
 # furthest injected input timestamp instead of silently filling the pause gap.
 before=len(ev)
 req({'type':'live_start','request':45,'device':'inject:'+str(longp),'lang':'ru','beam':4,'hotwords':[]})
 st=wait(ev,lambda e:e.get('type')=='started' and e.get('request')==45,8)
 time.sleep(0.5)
 req({'type':'live_pause','request':45})
 time.sleep(0.8)
 req({'type':'live_resume','request':45})
 time.sleep(0.5)
 req({'type':'live_stop','request':45})
 dn=wait(ev,lambda e:e.get('type')=='done' and e.get('request')==45,10)
 recent=ev[before:]
 levels=[e for e in recent if e.get('type')=='level' and e.get('request')==45]
 max_input=max([e.get('at',0.0) for e in levels] or [0.0])
 ratio=(dn or {}).get('audio',0.0)/max_input if max_input else 0.0
 checks['injected_pause_resume']={'pass':bool(st and dn and not dn.get('cancelled')) and max_input>1.0 and ratio<0.8,'simulated_input':bool((st or {}).get('simulated_input')),'not_microphone':True,'max_input_at':max_input,'recognized_audio':(dn or {}).get('audio'),'ratio':ratio,'level_events':len(levels)}

 # Injected-file live finish must emit the upstream full-context Replace event.
 # This is not microphone evidence; it guards the streaming partial/commit
 # correction contract consumed by the Blood UI.
 para=Path('fixtures/piper-ru-paragraphs.flac')
 if para.exists():
  before=len(ev)
  req({'type':'live_start','request':46,'device':'inject:'+str(para),'lang':'ru','beam':4,'hotwords':[]})
  st=wait(ev,lambda e:e.get('type')=='started' and e.get('request')==46,8)
  dn=wait(ev,lambda e:e.get('type')=='done' and e.get('request')==46,30)
  recent=[e for e in ev[before:] if e.get('request')==46]
  commits=[e for e in recent if e.get('type')=='commit']
  reps=[e for e in recent if e.get('type')=='replace']
  commit_words=sum(len(e.get('words',[])) for e in commits)
  rep_words=sum(len(e.get('words',[])) for e in reps)
  newline_words=sum(1 for e in reps for w in e.get('words',[]) if '\n' in w.get('text',''))
  checks['injected_live_replace']={'pass':bool(st and dn and reps and rep_words>=commit_words and newline_words>0),'simulated_input':bool((st or {}).get('simulated_input')),'not_microphone':True,'commit_words':commit_words,'replace_words':rep_words,'newline_words':newline_words,'replace_events':len(reps)}
 else:
  checks['injected_live_replace']={'pass':False,'error':'piper-ru-paragraphs fixture missing'}

 # Fast low-CPU mode must preserve cooperative cancellation even while realtime injection is active.
 if para.exists():
  req({'type':'live_start','request':47,'device':'injectrt:'+str(para),'lang':'ru','beam':4,'low_cpu':True,'hotwords':[]})
  st=wait(ev,lambda e:e.get('type')=='started' and e.get('request')==47,5)
  time.sleep(0.6)
  req({'type':'cancel','request':47})
  dn=wait(ev,lambda e:e.get('type')=='done' and e.get('request')==47,10)
  checks['lowcpu_cancel']={'pass':bool(st and dn and dn.get('cancelled')),'simulated_input':bool((st or {}).get('simulated_input')),'not_microphone':True,'cancelled':bool((dn or {}).get('cancelled'))}

 # Deterministic local capture failure mocks. These are not devices and not
 # microphone evidence; they exercise the same terminal/error contracts used
 # by cpal permission, missing-device, input-gap and hot-unplug failures.
 for request,device,key,needle_text in [
  (60,'mock:denied','mock_permission_denied','permission denied'),
  (61,'mock:no-device','mock_no_device','no input audio device'),
 ]:
  before=len(ev)
  req({'type':'live_start','request':request,'device':device,'lang':'ru','beam':4,'hotwords':[]})
  er=wait(ev,lambda e,r=request,n=needle_text:e.get('type')=='error' and e.get('request')==r and n in e.get('message',''),5)
  recent=ev[before:]
  checks[key]={'pass':bool(er),'mock':True,'not_microphone':True,'error':er,'started':any(e.get('type')=='started' and e.get('request')==request for e in recent)}

 before=len(ev)
 req({'type':'live_start','request':62,'device':'mockunplug:'+str(Path(a.speech).resolve()),'lang':'ru','beam':4,'hotwords':[]})
 st=wait(ev,lambda e:e.get('type')=='started' and e.get('request')==62,8)
 dn=wait(ev,lambda e:e.get('type')=='done' and e.get('request')==62,12)
 recent=[e for e in ev[before:] if e.get('request')==62]
 er=[e for e in recent if e.get('type')=='error' and 'hot-unplug' in e.get('message','')]
 checks['mock_hot_unplug']={'pass':bool(st and dn and er and not dn.get('cancelled')),'mock':True,'not_microphone':True,'simulated_input':bool((st or {}).get('simulated_input')),'errors':er,'done':dn}

 before=len(ev)
 req({'type':'live_start','request':63,'device':'mockdropout:'+str(Path(a.speech).resolve()),'lang':'ru','beam':4,'hotwords':[]})
 st=wait(ev,lambda e:e.get('type')=='started' and e.get('request')==63,8)
 dn=wait(ev,lambda e:e.get('type')=='done' and e.get('request')==63,15)
 recent=[e for e in ev[before:] if e.get('request')==63]
 levels=[e for e in recent if e.get('type')=='level']
 gaps=[b.get('at',0.0)-a.get('at',0.0) for a,b in zip(levels,levels[1:])]
 errors=[e for e in recent if e.get('type')=='error']
 max_gap=max(gaps or [0.0])
 checks['mock_capture_dropout']={'pass':bool(st and dn and not dn.get('cancelled') and not errors and max_gap>0.7),'mock':True,'not_microphone':True,'simulated_input':bool((st or {}).get('simulated_input')),'max_input_gap':max_gap,'level_events':len(levels),'errors':errors,'done':dn}

 # Configurable standalone-VAD silence auto-stop. Realtime injection is not a
 # microphone; this checks pipeline termination and the machine-readable reason.
 if speech_tail.exists():
  before=len(ev)
  req({'type':'live_start','request':64,'device':'injectrt:'+str(speech_tail),'lang':'ru','beam':4,'hotwords':[],'silence_stop_ms':700,'vad_on':0.08,'vad_off':0.04})
  st=wait(ev,lambda e:e.get('type')=='started' and e.get('request')==64,5)
  dn=wait(ev,lambda e:e.get('type')=='done' and e.get('request')==64,8)
  recent=[e for e in ev[before:] if e.get('request')==64]
  checks['vad_silence_autostop']={'pass':bool(st and dn and dn.get('stop_reason')=='silence' and dn.get('audio',99)<4.4 and not dn.get('cancelled')),'simulated_input':bool((st or {}).get('simulated_input')),'not_microphone':True,'audio':(dn or {}).get('audio'),'stop_reason':(dn or {}).get('stop_reason'),'overflow':sum(1 for e in recent if e.get('type')=='overflow')}
 else:
  checks['vad_silence_autostop']={'pass':False,'error':'speech tail fixture missing'}

 # Speech after a brief intra-turn silence shorter than the configured stop window
 # must re-arm the monitor: auto-stop is end-of-input assistance, not truncation of
 # a later utterance inside the same turn. A genuinely longer silence is supposed to stop.
 if speech_gap.exists():
  before=len(ev); req({'type':'live_start','request':129,'device':'injectrt:'+str(speech_gap),'lang':'ru','beam':4,'hotwords':[],'silence_stop_ms':700,'vad_on':0.08,'vad_off':0.04})
  dn,st=wait_done(ev,129,18)
  recent=ev[before:]
  checks['vad_silence_resume_not_truncated']={'pass':bool(st and dn and not dn.get('cancelled') and dn.get('audio',0)>4.8 and dn.get('stop_reason')!='silence'),'simulated_input':bool((st or {}).get('simulated_input')),'not_microphone':True,'audio':(dn or {}).get('audio'),'stop_reason':(dn or {}).get('stop_reason'),'overflow':sum(1 for e in recent if e.get('type')=='overflow')}
 else:
  checks['vad_silence_resume_not_truncated']={'pass':False,'error':'speech gap fixture missing'}

 # Invalid silence/VAD values are rejected before capture starts.
 for request,cfg,key,needle in [
  (65,{'silence_stop_ms':100},'invalid_silence_rejected','silence_stop_ms'),
  (66,{'silence_stop_ms':700,'vad_on':0.2,'vad_off':0.8},'invalid_vad_thresholds_rejected','invalid live vad thresholds'),
  (67,{'redecode_refresh_ms':40},'invalid_redecode_refresh_rejected','redecode_refresh_ms'),
  (68,{'final_beam':17},'invalid_final_beam_rejected','final_beam'),
  (69,{'live_beam':17},'invalid_live_beam_rejected','live_beam'),
  (70,{'redecode_backoff_ms':40},'invalid_redecode_backoff_rejected','redecode_backoff_ms'),
  (71,{'redecode_warmup_ms':100},'invalid_redecode_warmup_rejected','redecode_warmup_ms'),
  (72,{'inject_chunk_ms':10},'invalid_inject_chunk_rejected','inject_chunk_ms'),
 ]:
  before=len(ev)
  req({'type':'live_start','request':request,'device':'injectrt:'+str(speech_tail),'lang':'ru','beam':4,'hotwords':[],**cfg})
  er=wait(ev,lambda e,r=request,n=needle:e.get('type')=='error' and e.get('request')==r and n in e.get('message',''),5)
  started=any(e.get('type')=='started' and e.get('request')==request for e in ev[before:])
  checks[key]={'pass':bool(er) and not started,'error':er,'started':started}

 # repeated sessions in one process
 ok=0
 for ix in range(30,36):
  req({'type':'file','request':ix,'path':a.speech,'lang':'ru','beam':4})
  if wait(ev,lambda e,i=ix:e.get('type')=='done' and e.get('request')==i): ok+=1
 checks['repeat_sessions']={'pass':ok==6,'completed':ok,'requested':6}
 try: req({'type':'shutdown'}); p.stdin.close(); p.wait(timeout=5)
 except Exception: p.kill()
 passed=sum(1 for x in checks.values() if x['pass']); total=len(checks)
 print(json.dumps({'pass':passed==total,'passed':passed,'total':total,'checks':checks,'stderr':''.join(err)},ensure_ascii=False,indent=2))
 raise SystemExit(0 if passed==total else 1)
if __name__=='__main__': main()
