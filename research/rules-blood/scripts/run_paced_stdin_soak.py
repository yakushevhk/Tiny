#!/usr/bin/env python3
"""Wall-clock-paced stdin PCM streaming soak for the Pure Blood rule runtime.

This is not accelerated simulation: chunks are written to the genuine `stream-stdin`
CLI at realtime pacing. It still uses licensed injected files, not microphone hardware.
"""
import argparse,hashlib,json,os,resource,subprocess,threading,time,wave
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]

def readpcm(p):
    with wave.open(p,'rb') as w:
        assert w.getnchannels()==1 and w.getsampwidth()==2 and w.getframerate()==16000
        return w.readframes(w.getnframes())

def cpu_time(pid):
    try:
        parts=open(f'/proc/{pid}/stat').read().rpartition(')')[2].split()
        return (int(parts[11])+int(parts[12]))/os.sysconf(os.sysconf_names['SC_CLK_TCK'])
    except Exception:return None

def rss_kib(pid):
    try:
        for line in open(f'/proc/{pid}/status'):
            if line.startswith('VmRSS:'):return int(line.split()[1])
    except Exception:pass
    return None

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--binary',required=True);ap.add_argument('--rules',required=True);ap.add_argument('--minutes',type=float,default=30.0);ap.add_argument('--chunk-ms',type=int,default=20);ap.add_argument('--manifest',default=str(ROOT/'research/rules-blood/data/msc-ru-manifest.jsonl'));ap.add_argument('--split',default='heldout');ap.add_argument('--out',default=str(ROOT/'research/rules-blood/results/rules-paced-stdin-soak.json'));a=ap.parse_args()
    rows=[x for x in (json.loads(line) for line in open(a.manifest)) if x['split']==a.split]
    clips=[(x['id'],x['label'],readpcm(x['path'])) for x in rows]
    chunk_bytes=32*a.chunk_ms;gap=np.zeros(3200,dtype='<i2').tobytes() # 200 ms reset silence
    cmd=[a.binary,'stream-stdin',a.rules,str(a.chunk_ms),'100']
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    lines=[];read_done=threading.Event()
    def reader():
        for line in proc.stdout:
            try:lines.append(json.loads(line))
            except Exception:lines.append({'type':'parse-error','raw':line.decode('utf-8','replace')})
        read_done.set()
    th=threading.Thread(target=reader,daemon=True);th.start()
    target=a.minutes*60.0;start=time.perf_counter();cpu0=cpu_time(proc.pid);peak=rss_kib(proc.pid) or 0
    injected=[];written=0;nextt=start;rowi=0
    while time.perf_counter()-start < target:
        cid,label,pcm=clips[rowi%len(clips)];rowi+=1
        data=pcm+gap
        injected.append({'row':rowi,'id':cid,'label':label,'bytes':len(data),'started_at':time.perf_counter()-start})
        for off in range(0,len(data),chunk_bytes):
            part=data[off:off+chunk_bytes]
            proc.stdin.write(part);written+=len(part)
            nextt += len(part)/32.0/1000.0  # bytes/(32 bytes per ms)/1000
            delay=nextt-time.perf_counter()
            if delay>0:time.sleep(delay)
        proc.stdin.flush()
        r=rss_kib(proc.pid)
        if r:peak=max(peak,r)
    cpu1=cpu_time(proc.pid)
    proc.stdin.close();rc=proc.wait(timeout=30);th.join(timeout=5)
    end=time.perf_counter();stderr=proc.stderr.read().decode('utf-8','replace')
    finals=[x for x in lines if x.get('type') in ('final','unknown')]
    stable=[x for x in lines if x.get('type')=='stable']
    partial=[x for x in lines if x.get('type')=='partial']
    res={'type':'paced-stdin-soak','command':' '.join(cmd),'minutes_requested':a.minutes,'wall_seconds':end-start,'audio_seconds_injected':written/32000.0,'rows_injected':len(injected),'chunk_ms':a.chunk_ms,'returncode':rc,'stderr':stderr,'events':len(lines),'partial_events':len(partial),'stable_events':len(stable),'final_or_unknown_events':len(finals),'missing_final_rows':sum(0 if any((z.get('at') or 0.0)>=x['started_at'] and (zi+1==len(injected) or (z.get('at') or 0.0)<injected[zi+1]['started_at']+0.5) for z in finals) else 1 for zi,x in enumerate(injected)),'cpu_seconds':None if cpu0 is None or cpu1 is None else cpu1-cpu0,'cpu_per_audio_second':None if cpu0 is None or cpu1 is None else (cpu1-cpu0)/(written/32000.0),'peak_rss_kib':peak,'event_sha256':hashlib.sha256(json.dumps(lines,sort_keys=True).encode()).hexdigest(),'note':'wall-clock paced stdin PCM injection; licensed files plus 200ms silence gaps; not microphone hardware'}
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps({'summary':res,'events':lines,'injected':injected},ensure_ascii=False))
    print(json.dumps(res,ensure_ascii=False))
if __name__=='__main__':main()
