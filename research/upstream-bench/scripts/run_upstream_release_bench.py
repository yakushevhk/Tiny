#!/usr/bin/env python3
"""Run an upstream-pinned TinyASR release-mode benchmark outside the Blood app.

The upstream library is cloned/copied unmodified at the pinned commit. A temporary
example driver is added only to the disposable build tree; no upstream source file is
patched. Input is converted locally to 16 kHz mono f32le before measurement.
"""
import argparse,hashlib,json,os,platform,shutil,subprocess,sys,time
from pathlib import Path
PIN='c2e03f26442ab2e4b9e14c3919a85eede2f86d84'
UPSTREAM='https://github.com/dkaraush/tinyasr'

def run(cmd,**kw):
 return subprocess.run(cmd,check=True,text=True,capture_output=True,**kw)

def sha(path):
 h=hashlib.sha256();
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def prepare(root):
 root=Path(root)
 if not (root/'.git').exists():
  if root.exists(): shutil.rmtree(root)
  run(['git','clone','--filter=blob:none',UPSTREAM,str(root)])
 cur=run(['git','rev-parse','HEAD'],cwd=root).stdout.strip()
 if cur!=PIN: run(['git','checkout',PIN],cwd=root)
 # Require an unmodified upstream library; the only added file is our disposable example.
 status=run(['git','status','--short'],cwd=root).stdout.splitlines()
 bad=[x for x in status if not (x.endswith('examples/upstream_release_bench.rs') or x.endswith(' input.f32le') or x.endswith('?? input.f32le'))]
 if bad: raise SystemExit('upstream tree has modifications outside disposable bench example: '+repr(bad))
 (root/'examples').mkdir(exist_ok=True)
 src=Path(__file__).with_name('upstream_release_bench.rs')
 shutil.copyfile(src,root/'examples/upstream_release_bench.rs')
 return root

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('audio'); ap.add_argument('--out',required=True); ap.add_argument('--work',default='/tmp/tinyasr-upstream-release-bench'); ap.add_argument('--models',default='models'); ap.add_argument('--modes',default='file,paced,unpaced'); ap.add_argument('--chunks',default='100'); a=ap.parse_args()
 root=prepare(a.work)
 raw=Path(a.work)/'input.f32le'
 run(['ffmpeg','-y','-v','error','-i',str(Path(a.audio).resolve()),'-ar','16000','-ac','1','-f','f32le',str(raw)])
 models=Path(a.models)
 cases=[]
 if 'file' in a.modes.split(','):
  cases += [('file',4,100,0)]
 if 'unpaced' in a.modes.split(','):
  cases += [('unpaced',4,100,1),('unpaced',4,100,0),('unpaced',8,100,0)]
 if 'paced' in a.modes.split(','):
  for ch in [int(x) for x in a.chunks.split(',') if x.strip()]: cases.append(('paced',4,ch,1))
 rows=[]
 for mode,beam,chunk,low in cases:
  cmd=['cargo','run','--release','--example','upstream_release_bench','--',str((models/'en-ru-uk.tzf').resolve()),str((models/'silero_vad.onnx').resolve()),str((models/'tinypar.tpar').resolve()),str(raw),mode,str(beam),str(chunk),str(low)]
  p=run(cmd,cwd=root)
  line=p.stdout.strip().splitlines()[-1]
  row=json.loads(line); row['command']=' '.join(cmd); rows.append(row)
  print(json.dumps(row,ensure_ascii=False))
 upstream_head=run(['git','rev-parse','HEAD'],cwd=root).stdout.strip()
 out={'upstream':UPSTREAM,'pinned_commit':PIN,'actual_commit':upstream_head,'unmodified_upstream_library':True,'bench_driver':'research/upstream-bench/scripts/upstream_release_bench.rs copied into disposable upstream examples','input_audio':str(Path(a.audio).resolve()),'audio_sha256':sha(a.audio),'not_owner_clip':True,'model_sha256':sha(models/'en-ru-uk.tzf'),'vad_sha256':sha(models/'silero_vad.onnx'),'tinypar_sha256':sha(models/'tinypar.tpar'),'hardware':{'platform':platform.platform(),'machine':platform.machine(),'cpu':open('/proc/cpuinfo').read().split('model name')[1].split('\n')[0].split(':',1)[1].strip() if Path('/proc/cpuinfo').exists() and 'model name' in open('/proc/cpuinfo').read() else 'unknown','logical_cpus':os.cpu_count()},'rows':rows}
 Path(a.out).parent.mkdir(parents=True,exist_ok=True); Path(a.out).write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({'out':a.out,'cases':len(rows)},indent=2))
if __name__=='__main__': main()
