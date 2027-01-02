#!/usr/bin/env python3
"""Sample whole-process-tree RSS/thread/CPU usage for desktop+bridge soak runs."""
import argparse,json,os,platform,time
from pathlib import Path

def tree_pids(root):
    pairs=[]
    try:
        for line in os.popen("ps -eo pid=,ppid= -o comm=").read().splitlines():
            parts=line.split(None,2)
            if len(parts)>=2: pairs.append((int(parts[0]),int(parts[1]),parts[2] if len(parts)>2 else ""))
    except Exception: return {root}
    out={root}; changed=True
    while changed:
        changed=False
        for pid,ppid,_ in pairs:
            if ppid in out and pid not in out: out.add(pid); changed=True
    return out

def proc(pid):
    try:
        st=Path(f"/proc/{pid}/status").read_text(errors="ignore")
        stat=Path(f"/proc/{pid}/stat").read_text(errors="ignore")
        def val(k):
            import re
            m=re.search(rf"^{k}:\s*(\d+)",st,re.M); return int(m.group(1)) if m else 0
        # Fields after comm are space-separated; utime/stime are fields 14/15 (1-based).
        rest=stat.rsplit(')',1)[1].split()
        jiffies=int(rest[11])+int(rest[12])
        return {'rss':val('VmRSS'),'threads':val('Threads'),'jiffies':jiffies}
    except Exception: return None

def hardware():
    cpu=''
    try:
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name'): cpu=line.split(':',1)[1].strip(); break
    except Exception: pass
    return {'platform':platform.platform(),'cpu':cpu,'logical_cpus':os.cpu_count()}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--pid',type=int,required=True); ap.add_argument('--out',required=True); ap.add_argument('--duration',type=float,default=1900); ap.add_argument('--interval',type=float,default=1.0)
    a=ap.parse_args(); hz=os.sysconf('SC_CLK_TCK'); t0=time.time(); rows=[]; last=None
    while time.time()-t0<a.duration:
        pids=tree_pids(a.pid); ps=[proc(p) for p in pids]; ps=[x for x in ps if x]
        now=time.time(); cur={'wall':now-t0,'pids':sorted(pids),'rss_kib':sum(x['rss'] for x in ps),'threads':sum(x['threads'] for x in ps),'jiffies':sum(x['jiffies'] for x in ps),'processes':len(ps)}
        if last:
            dt=now-last['time']; dj=cur['jiffies']-last['jiffies']
            cur['cpu_percent']=dj/hz/dt*100 if dt>0 else 0
        else: cur['cpu_percent']=0
        if ps:
            rows.append(cur); last={'time':now,'jiffies':cur['jiffies']}
        else:
            break
        time.sleep(a.interval)
    cpu_rows=[r['cpu_percent'] for r in rows if r.get('processes',0)>0 and r.get('cpu_percent',0)>=0]
    cpu_rows=sorted(cpu_rows)
    out={'root_pid':a.pid,'hardware':hardware(),'samples':rows,
         'peak_rss_kib':max([r['rss_kib'] for r in rows] or [0]),
         'end_rss_kib':rows[-1]['rss_kib'] if rows else 0,
         'peak_threads':max([r['threads'] for r in rows] or [0]),
         'cpu_percent_p50':cpu_rows[len(cpu_rows)//2] if cpu_rows else 0,
         'cpu_percent_p95':cpu_rows[int((len(cpu_rows)-1)*.95)] if cpu_rows else 0,
         'duration_wall':rows[-1]['wall'] if rows else 0}
    p=Path(a.out); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:out[k] for k in ['peak_rss_kib','end_rss_kib','peak_threads','cpu_percent_p50','cpu_percent_p95','duration_wall']},indent=2))
if __name__=='__main__': main()
