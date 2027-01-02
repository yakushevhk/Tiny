#!/usr/bin/env python3
"""Run benchmark_live_injected with process-tree CPU/RSS monitoring."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('manifest'); ap.add_argument('--out',required=True); ap.add_argument('--resources',required=True); ap.add_argument('--bridge',default='bridge/target/release/tiny-bridge'); ap.add_argument('--rows-per-lang',type=int,default=200); ap.add_argument('--split',default='dev'); ap.add_argument('--redecode-onset-ms',type=int,default=0); ap.add_argument('--redecode-refresh-ms',type=int,default=0); ap.add_argument('--final-beam',type=int,default=0); ap.add_argument('--redecode-backoff-ms',type=int,default=0); ap.add_argument('--redecode-warmup-ms',type=int,default=0); ap.add_argument('--inject-chunk-ms',type=int,default=0); ap.add_argument('--stable-partials',action='store_true'); ap.add_argument('--hide-stream-tail',action='store_true'); a=ap.parse_args()
 cmd=[sys.executable,'scripts/benchmark_live_injected.py',a.manifest,'--bridge',a.bridge,'--out',a.out,'--split',a.split,'--per-lang',str(a.rows_per_lang),'--realtime','--threads','4','--low-cpu','--redecode-onset-ms',str(a.redecode_onset_ms),'--redecode-refresh-ms',str(a.redecode_refresh_ms),'--final-beam',str(a.final_beam),'--redecode-backoff-ms',str(a.redecode_backoff_ms),'--redecode-warmup-ms',str(a.redecode_warmup_ms),'--inject-chunk-ms',str(a.inject_chunk_ms)]
 if a.stable_partials: cmd.append('--stable-partials')
 if a.hide_stream_tail: cmd.append('--hide-stream-tail')
 p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 time.sleep(.2)
 res=Path(a.resources); mon=subprocess.Popen([sys.executable,'scripts/soak_process_tree.py','--pid',str(p.pid),'--out',str(res),'--duration','1800','--interval','0.5'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 output,_=p.communicate(); mon.wait(timeout=10)
 row={'cmd':cmd,'returncode':p.returncode,'benchmark_output_tail':(output or '')[-1000:],'summary_path':a.out+'/summary.json','resources_path':a.resources}
 sp=Path(a.out+'/summary.json')
 if sp.exists(): row['summary']=json.loads(sp.read_text())
 rp=Path(a.resources)
 if rp.exists():
  r=json.loads(rp.read_text()); row['resources']={k:r.get(k) for k in ['peak_rss_kib','end_rss_kib','peak_threads','cpu_percent_p50','cpu_percent_p95','duration_wall']}
  ss=r.get('samples') or []
  if len(ss)>=2:
   hz=os.sysconf('SC_CLK_TCK')
   row['resources']['cpu_seconds_first_last_jiffy']=(ss[-1].get('jiffies',0)-ss[0].get('jiffies',0))/hz
   total=0.0
   for prev,cur in zip(ss,ss[1:]):
    dt=cur.get('wall',0)-prev.get('wall',0)
    if dt>0 and cur.get('cpu_percent',0)>0: total += cur['cpu_percent']/100.0*dt
   row['resources']['cpu_seconds_total']=total
   row['resources']['cpu_seconds_method']='positive per-interval process-tree CPU integral; first/last jiffy difference is retained only as diagnostic because child jiffies disappear at exit'
   row['resources']['sample_wall']=ss[-1].get('wall',0)-ss[0].get('wall',0)
 print(json.dumps(row,indent=2)[:5000])
 raise SystemExit(p.returncode)
if __name__=='__main__': main()
