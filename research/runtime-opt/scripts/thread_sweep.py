#!/usr/bin/env python3
"""Paired wall/CPU/RSS thread-count sweep for the unchanged Tiny bridge/model.

The benchmark sends the same file repeatedly through one bridge per thread count.
It records output-event hashes so a faster row that changes recognition text is
visible instead of being silently compared as equal accuracy.
"""
import argparse, hashlib, json, os, re, statistics, subprocess, sys, threading, time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'research/runtime-opt/results'
OUT.mkdir(parents=True,exist_ok=True)
MODEL_SHA='78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69'
VAD_SHA='f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31'
PARA_SHA='0a1d94dd4580a67ba3a38946ff66681e2640bf02e411604410a12b6103896ac9'

def reader(proc,events,errors):
    threading.Thread(target=lambda: errors.extend(proc.stderr.readlines()),daemon=True).start()
    for line in proc.stdout:
        try: events.append(json.loads(line))
        except Exception: pass

def spawn(bridge):
    p=subprocess.Popen([str(bridge)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)
    ev=[]; er=[]; threading.Thread(target=reader,args=(p,ev,er),daemon=True).start()
    return p,ev,er

def send(p,x):
    p.stdin.write(json.dumps(x,separators=(',',':'))+'\n'); p.stdin.flush()

def stat(pid):
    try:
        st=Path(f'/proc/{pid}/status').read_text()
        def val(k):
            m=re.search(rf'^{k}:\s*(\d+)',st,re.M); return int(m.group(1)) if m else 0
        sp=Path(f'/proc/{pid}/stat').read_text().split()
        return {'rss_kib':val('VmRSS'),'threads':val('Threads'),'ticks':int(sp[13])+int(sp[14])}
    except Exception: return {'rss_kib':0,'threads':0,'ticks':0}

def sampler(pid,rows,stop):
    def loop():
        while not stop[0]:
            rows.append((time.time(),stat(pid))); time.sleep(.01)
    threading.Thread(target=loop,daemon=True).start()

def wait_event(events,typ,request=None,timeout=30):
    end=time.time()+timeout
    while time.time()<end:
        for e in events:
            if e.get('type')==typ and (request is None or e.get('request')==request): return e
        time.sleep(.005)
    return None

def shutdown(p):
    if p.poll() is not None: return
    try: send(p,{'type':'shutdown'}); p.stdin.close()
    except Exception: pass
    try: p.wait(timeout=4)
    except Exception:
        p.kill(); p.wait(timeout=3)

def pct(xs,p):
    if not xs: return None
    xs=sorted(xs); k=(len(xs)-1)*p/100; lo=int(k); hi=min(lo+1,len(xs)-1); f=k-lo
    return xs[lo]*(1-f)+xs[hi]*f

def summary(rows,key):
    vals=[r[key] for r in rows if r.get(key) is not None]
    return {'n':len(vals),'mean':statistics.mean(vals) if vals else None,'p50':pct(vals,50),'p95':pct(vals,95),'min':min(vals) if vals else None,'max':max(vals) if vals else None}

def host_info():
    cpu=''; flags=[]
    try:
        for line in open('/proc/cpuinfo',encoding='utf8',errors='ignore'):
            if line.startswith('model name') and not cpu: cpu=line.split(':',1)[1].strip()
            if line.startswith('flags') and not flags: flags=line.split(':',1)[1].split()
    except Exception: pass
    return {'cpus':os.cpu_count(),'platform':sys.platform,'cpu':cpu,'avx2':'avx2' in flags,'fma':'fma' in flags,'avx512':any(x.startswith('avx512') for x in flags),'vnni':any('vnni' in x for x in flags)}

def run_count(bridge,models,audio,threads,reps):
    p,ev,er=spawn(bridge)
    send(p,{'type':'load','model':str(models/'en-ru-uk.tzf'),'vad':str(models/'silero_vad.onnx'),'para':str(models/'tinypar.tpar'),'model_sha256':MODEL_SHA,'vad_sha256':VAD_SHA,'para_sha256':PARA_SHA,'threads':threads})
    if not wait_event(ev,'loaded',timeout=20):
        shutdown(p); raise RuntimeError(f'load failed threads={threads}: '+''.join(er)[-500:])
    rows=[]; samples=[]; stop=[False]; sampler(p.pid,samples,stop)
    # Warm the worker pool and allocator once; measured rows are steady-state.
    for rep in range(reps+1):
        req=1000+rep
        before=stat(p.pid); t0=time.time()
        send(p,{'type':'file','request':req,'path':str(audio),'lang':'ru','beam':4})
        done=wait_event(ev,'done',req,timeout=90)
        wall=time.time()-t0; after=stat(p.pid)
        if not done: break
        words=[]
        for e in ev:
            if e.get('request')==req and e.get('type') in ('commit','replace'):
                words.extend(e.get('words') or [])
        text=' '.join(w.get('text','') for w in words)
        row={'rep':rep,'wall_s':wall,'audio_s':done.get('audio'),'rtf':done.get('realtime_factor'),'engine_elapsed_s':done.get('elapsed'),'cpu_s':(after['ticks']-before['ticks'])/os.sysconf('SC_CLK_TCK'),'rss_end_kib':after['rss_kib'],'output_sha256':hashlib.sha256(text.encode()).hexdigest(),'word_count':len(words)}
        if rep: rows.append(row)
    # Measure process idle CPU over a quiet window after inference.
    idle_before=stat(p.pid); time.sleep(2.0); idle_after=stat(p.pid)
    stop[0]=True
    peaks={'peak_rss_kib':max((x[1]['rss_kib'] for x in samples),default=0),'max_threads':max((x[1]['threads'] for x in samples),default=0)}
    shutdown(p)
    out={'threads':threads,'rows':rows,**peaks,'idle_cpu_s_over_2s':(idle_after['ticks']-idle_before['ticks'])/os.sysconf('SC_CLK_TCK'),'wall_s_summary':summary(rows,'wall_s'),'cpu_s_summary':summary(rows,'cpu_s'),'rtf_summary':summary(rows,'rtf'),'distinct_output_hashes':sorted(set(r['output_sha256'] for r in rows)),'stderr_tail':''.join(er)[-1000:]}
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--reps',type=int,default=5); ap.add_argument('--threads',default='1,2,4,8'); ap.add_argument('--audio',default=str(ROOT/'fixtures/piper-ru-paragraphs.flac')); ap.add_argument('--bridge',default=str(ROOT/'bridge/target/release/tiny-bridge')); ap.add_argument('--models',default=str(ROOT/'models')); ap.add_argument('--out',default=str(OUT/'thread-sweep-baseline.json'))
    a=ap.parse_args()
    rows=[]
    for t in [int(x) for x in a.threads.split(',') if x]:
        print('running threads',t,flush=True)
        rows.append(run_count(Path(a.bridge),Path(a.models),Path(a.audio),t,a.reps))
    hashes=set(x for r in rows for x in r['distinct_output_hashes'])
    base=next((r for r in rows if r['threads']==4),rows[0])
    for r in rows:
        b=base['cpu_s_summary']['mean']; c=r['cpu_s_summary']['mean']
        bw=base['wall_s_summary']['p95']; cw=r['wall_s_summary']['p95']
        r['vs_threads4']={'cpu_s_mean_ratio':c/b if b and c else None,'wall_p95_ratio':cw/bw if bw and cw else None}
    out={'generated_by':'research/runtime-opt/scripts/thread_sweep.py','audio':str(Path(a.audio)),'audio_sha256':hashlib.sha256(Path(a.audio).read_bytes()).hexdigest(),'host':host_info(),'reps':a.reps,'thread_rows':rows,'all_output_hashes_equal':len(hashes)==1,'output_hashes':sorted(hashes),'note':'same audio and process-level CPU ticks; output hash equality is necessary but not sufficient for full WER equality'}
    Path(a.out).write_text(json.dumps(out,ensure_ascii=False,indent=2))
    print(json.dumps({'out':a.out,'all_output_hashes_equal':out['all_output_hashes_equal'],'threads':[{ 'threads':r['threads'],'wall_mean':r['wall_s_summary']['mean'],'cpu_mean':r['cpu_s_summary']['mean'],'wall_p95':r['wall_s_summary']['p95'],'idle_cpu':r['idle_cpu_s_over_2s'],'peak_rss':r['peak_rss_kib']} for r in rows]},indent=2))
if __name__=='__main__': main()
