#!/usr/bin/env python3
import argparse,json,os,subprocess,sys,time
from pathlib import Path

def run_case(root, manifest, case, extra, rows):
    outdir=root/'research/runtime-opt/results'/f'live-pair-{case}'
    res=root/'research/runtime-opt/results'/f'live-pair-{case}-resources.json'
    cmd=[sys.executable,'scripts/benchmark_live_injected.py',str(manifest),'--out',str(outdir),'--split','dev','--per-lang',str(rows),'--realtime','--threads','4']+extra
    p=subprocess.Popen(cmd,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    time.sleep(.2)
    mon=subprocess.Popen([sys.executable,'scripts/soak_process_tree.py','--pid',str(p.pid),'--out',str(res),'--duration','1200','--interval','0.5'],cwd=root,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    output,_=p.communicate()
    mon.wait(timeout=10)
    summary=outdir/'summary.json'
    row={'case':case,'returncode':p.returncode,'benchmark_output_tail':output[-1000:],'summary_path':str(summary),'resources_path':str(res)}
    if summary.exists(): row['summary']=json.loads(summary.read_text())
    if res.exists():
      r=json.loads(res.read_text()); row['resources']={k:r.get(k) for k in ['peak_rss_kib','end_rss_kib','peak_threads','cpu_percent_p50','cpu_percent_p95','duration_wall']}
      ss=r.get('samples') or []
      if len(ss)>=2:
        hz=os.sysconf('SC_CLK_TCK'); row['resources']['cpu_seconds_total']=(ss[-1].get('jiffies',0)-ss[0].get('jiffies',0))/hz; row['resources']['sample_wall']=(ss[-1].get('wall',0)-ss[0].get('wall',0))
    return row

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--manifest',default='/tmp/tiny-robustness-corpus/manifest.jsonl'); ap.add_argument('--rows-per-lang',type=int,default=8)
    a=ap.parse_args(); root=Path.cwd()
    rows=[]
    rows.append(run_case(root,a.manifest,'normal',[],a.rows_per_lang))
    rows.append(run_case(root,a.manifest,'lowcpu',['--low-cpu'],a.rows_per_lang))
    out=root/'research/runtime-opt/results/live-lowcpu-pair.json'
    out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps({'rows':rows},indent=2)+'\n')
    print(json.dumps(rows,indent=2)[:6000])
if __name__=='__main__': main()
