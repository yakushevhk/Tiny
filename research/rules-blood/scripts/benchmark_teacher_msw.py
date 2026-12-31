#!/usr/bin/env python3
"""Sequential paired CPU benchmark of the upstream TinyASR teacher on MSW rows.

Research-only teacher execution. The final Pure Blood rules runtime never invokes this
bridge, model, ONNX, or any neural inference.
"""
import argparse,json,os,queue,subprocess,threading,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]

def cpu_time(pid):
    parts=open(f'/proc/{pid}/stat').read().rpartition(')')[2].split()
    return (int(parts[11])+int(parts[12]))/os.sysconf(os.sysconf_names['SC_CLK_TCK'])

def rss_kib(pid):
    try:
        for line in open(f'/proc/{pid}/status'):
            if line.startswith('VmRSS:'):return int(line.split()[1])
    except Exception:pass
    return None

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--bridge',default=str(ROOT/'bridge/target/release/tiny-bridge'))
    ap.add_argument('--manifest',default=str(ROOT/'research/rules-blood/data/msw-ru-distinct50-d3-train80-manifest.jsonl'))
    ap.add_argument('--split',default='validation')
    ap.add_argument('--beam',type=int,default=1)
    ap.add_argument('--threads',type=int,default=1)
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--out',required=True)
    a=ap.parse_args()
    rows=[x for x in (json.loads(line) for line in open(a.manifest)) if x['split']==a.split]
    if a.limit:rows=rows[:a.limit]
    proc=subprocess.Popen([a.bridge],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)
    q=queue.Queue();lines=[]
    def reader():
        for line in proc.stdout:
            try:
                ev=json.loads(line);lines.append(ev);q.put(ev)
            except Exception:pass
    threading.Thread(target=reader,daemon=True).start()
    def send(x):
        proc.stdin.write(json.dumps(x,ensure_ascii=False)+'\n');proc.stdin.flush()
    def wait_type(kind,request=None):
        while True:
            ev=q.get(timeout=30)
            if ev.get('type')==kind and (request is None or ev.get('request')==request):return ev
    root=ROOT
    load={'type':'load','model':str(root/'models/en-ru-uk.tzf'),'vad':str(root/'models/silero_vad.onnx'),'para':str(root/'models/tinypar.tpar'),'model_sha256':'78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69','vad_sha256':'f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31','para_sha256':'0a1d94dd4580a67ba3a38946ff66681e2640bf02e411604410a12b6103896ac9','threads':a.threads,'vad_on':0.08,'vad_off':0.04,'vad_dynamic':False}
    wall0=time.perf_counter();cpu_start=cpu_time(proc.pid)
    send(load);wait_type('loaded')
    cpu_loaded=cpu_time(proc.pid);wall_loaded=time.perf_counter()
    results=[];audio=0.0
    for i,row in enumerate(rows,1):
        send({'type':'file','request':i,'path':row['path'],'lang':'ru','beam':a.beam,'hotwords':[],'context_score':3.0,'include_confidence':False})
        done=wait_type('done',i)
        audio+=float(done.get('audio') or 0.0)
        commits=[x for x in lines if x.get('type')=='commit' and x.get('request')==i]
        words=[w for x in commits for w in x.get('words',[])]
        text=' '.join(w.get('text','').strip('.!?…,') for w in words).strip()
        results.append({'id':row['id'],'true':row['label'],'teacher_text':text,'audio':done.get('audio'),'elapsed':done.get('elapsed'),'realtime_factor':done.get('realtime_factor'),'contains_true':row['label'].casefold() in text.casefold()})
    cpu_end=cpu_time(proc.pid);wall_end=time.perf_counter();peak=rss_kib(proc.pid)
    proc.stdin.close();proc.wait(timeout=10)
    summary={'type':'teacher-msw-sequential-file-benchmark','split':a.split,'rows':len(rows),'beam':a.beam,'threads':a.threads,'audio_seconds':audio,'wall_seconds_after_load':wall_end-wall_loaded,'cpu_seconds_after_load':cpu_end-cpu_loaded,'cpu_per_audio_second':(cpu_end-cpu_loaded)/audio if audio else None,'model_load_cpu_seconds':cpu_loaded-cpu_start,'model_load_wall_seconds':wall_loaded-wall0,'peak_rss_kib':peak,'contains_true_rate':sum(x['contains_true'] for x in results)/len(results),'note':'sequential accelerated file-mode teacher execution; not paced live streaming; research-only neural teacher'}
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps({'summary':summary,'rows':results},ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
