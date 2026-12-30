#!/usr/bin/env python3
"""Injected-file live latency/partial-instability benchmark.

This is intentionally not a microphone benchmark. It measures the bridge live pipeline with
file input injected by the local test-only `inject:` device.
"""
import argparse, atexit, json, statistics, subprocess, threading, time
from collections import defaultdict
from pathlib import Path

try:
    from benchmark_file import words as metric_words, first_last
except Exception:
    metric_words = None; first_last = None

MODEL_SHA="78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69"
VAD_SHA="f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"
PARA_SHA="0a1d94dd4580a67ba3a38946ff66681e2640bf02e411604410a12b6103896ac9"

def read_events(proc,events,errors):
    threading.Thread(target=lambda:errors.extend(proc.stderr.readlines()),daemon=True).start()
    for line in proc.stdout:
        try:
            e=json.loads(line); e["_received_at"]=time.time(); events.append(e)
        except Exception: pass

def pct(xs,p):
    if not xs: return 0.0
    xs=sorted(xs); k=(len(xs)-1)*p/100; lo=int(k); hi=min(lo+1,len(xs)-1); f=k-lo
    return xs[lo]*(1-f)+xs[hi]*f

def bootstrap_ci(values, iterations=1000, seed=17):
    vals=list(values)
    if not vals: return [0.0,0.0]
    import random
    rng=random.Random(seed); n=len(vals); means=[]
    for _ in range(iterations):
        means.append(sum(vals[rng.randrange(n)] for _ in range(n))/n)
    means.sort()
    return [means[int(0.025*(iterations-1))],means[int(0.975*(iterations-1))]]

def lev(a,b):
    if len(a)<len(b): a,b=b,a
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1): cur.append(min(prev[j]+1,cur[-1]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]

def wtext(ws):
    out=''
    for w in ws:
        text=w.get('text','')
        if text in ('\n','\n\n'):
            out=out.rstrip(' ')+text
            continue
        if out and not w.get('join') and not out.endswith('\n'): out+=' '
        out+=text
    return out.strip()
def partial_text(e): return (wtext(e.get('open',[]))+' '+wtext(e.get('tail',[]))).strip()

def choose(rows,per_lang):
    by=defaultdict(lambda: defaultdict(list))
    order=defaultdict(list)
    for r in rows:
        base=r['id'].rsplit('-',1)[0]
        if not by[r['lang']][base]: order[r['lang']].append(base)
        by[r['lang']][base].append(r)
    out=[]
    for lang in sorted(by):
        keys=order[lang]
        if per_lang>len(keys):
            for key in keys: out.extend(by[lang][key])
            continue
        # Pick evenly spaced utterance scripts and cycle variants independently,
        # avoiding the accidental all-same-variant selection caused by rows being
        # grouped in blocks of four.
        for pos in range(per_lang):
            key=keys[(pos*len(keys))//per_lang]
            xs=by[lang][key]
            out.append(xs[pos%len(xs)])
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('manifest'); ap.add_argument('--out',required=True); ap.add_argument('--split',default='dev')
    ap.add_argument('--per-lang',type=int,default=12); ap.add_argument('--beam',type=int,default=4); ap.add_argument('--threads',type=int,default=4); ap.add_argument('--low-cpu',action='store_true'); ap.add_argument('--gain-mode',choices=['off','vad'],default='off'); ap.add_argument('--realtime',action='store_true'); ap.add_argument('--hotwords',default=''); ap.add_argument('--vad-on',type=float); ap.add_argument('--vad-off',type=float); ap.add_argument('--vad-dynamic',action='store_true')
    ap.add_argument('--bridge',default='bridge/target/release/tiny-bridge'); ap.add_argument('--models',default='models')
    a=ap.parse_args()
    rows=[json.loads(x) for x in open(a.manifest,encoding='utf8')]
    if a.split!='all': rows=[r for r in rows if r.get('split')==a.split]
    rows=choose(rows,a.per_lang)
    if not rows: raise SystemExit('no rows selected')
    m=Path(a.models)
    proc=subprocess.Popen([a.bridge],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)
    def cleanup_bridge():
        if proc.poll() is not None: return
        try:
            proc.stdin.write('{"type":"shutdown"}\n'); proc.stdin.flush(); proc.stdin.close()
        except Exception: pass
        try: proc.wait(timeout=2)
        except Exception:
            try: proc.kill(); proc.wait(timeout=2)
            except Exception: pass
    atexit.register(cleanup_bridge)
    events=[]; errors=[]
    threading.Thread(target=read_events,args=(proc,events,errors),daemon=True).start()
    def send(x): proc.stdin.write(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n'); proc.stdin.flush()
    load_cmd={'type':'load','model':str(m/'en-ru-uk.tzf'),'vad':str(m/'silero_vad.onnx'),'para':str(m/'tinypar.tpar'),'model_sha256':MODEL_SHA,'vad_sha256':VAD_SHA,'para_sha256':PARA_SHA,'threads':a.threads}
    if a.vad_on is not None or a.vad_off is not None: load_cmd.update({'vad_on':a.vad_on,'vad_off':a.vad_off})
    if a.vad_dynamic: load_cmd['vad_dynamic']=True
    send(load_cmd)
    end=time.time()+10
    while time.time()<end and not any(e.get('type')=='loaded' for e in events): time.sleep(.01)
    if not any(e.get('type')=='loaded' for e in events): raise SystemExit('model load failed')
    results=[]; base=len(events)
    for ix,row in enumerate(rows,1):
        req=2000+ix; t0=time.time()
        send({'type':'live_start','request':req,'device':('injectrt:' if a.realtime else 'inject:')+row['path'],'lang':row['lang'],'beam':a.beam,'low_cpu':a.low_cpu,'hotwords':[x.strip() for x in a.hotwords.split(',') if x.strip()],'gain_mode':a.gain_mode})
        deadline=time.time()+max(20,row.get('duration',8)*2+15)
        done=None
        while time.time()<deadline:
            ds=[e for e in events if e.get('type')=='done' and e.get('request')==req]
            es=[e for e in events if e.get('type')=='error' and e.get('request')==req]
            if ds: done=ds[-1]; break
            if es: done={'error':es[-1].get('message','')}; break
            time.sleep(.005)
        evs=[e for e in events[base:] if e.get('request')==req]; base=len(events)
        partials=[e for e in evs if e.get('type')=='partial']
        commits=[e for e in evs if e.get('type')=='commit']
        replaces=[e for e in evs if e.get('type')=='replace']
        edits=[]; last=[]
        for e in partials:
            cur=partial_text(e).split()
            if last or cur: edits.append(lev(last,cur))
            last=cur
        first_partial=next((e for e in partials if '_received_at' in e and partial_text(e)),None)
        first_commit=next((e for e in commits if '_received_at' in e),None)
        final_wall=(done.get('_received_at',t0)-t0) if done and '_received_at' in done else (done.get('elapsed',0) if done else 0)
        final_words=[]
        committed_before_replace=[]
        replace_edit_distance=0
        for e in evs:
            if e.get('type')=='commit':
                final_words.extend(e.get('words',[]))
            elif e.get('type')=='replace':
                committed_before_replace=list(final_words)
                final_words=list(e.get('words',[]))
                replace_edit_distance=lev(wtext(committed_before_replace).split(),wtext(final_words).split())
        hyp=wtext(final_words)
        rw=metric_words(row.get('ref','')) if metric_words else []
        hw=metric_words(hyp) if metric_words else []
        fl=first_last(row.get('ref',''),hyp) if first_last else {'first_missing':False,'last_missing':False,'empty_hyp':not bool(hw)}
        results.append({'id':row['id'],'lang':row['lang'],'bucket':row.get('bucket',''),'variant':row.get('variant',''),'duration':row.get('duration',0),
            'ref':row.get('ref',''),'hyp':hyp,'wer':lev(rw,hw)/max(1,len(rw)) if rw else 0,
            'first_missing':fl['first_missing'],'last_missing':fl['last_missing'],'empty_hyp':fl['empty_hyp'],
            'simulated_input':True,'not_microphone':True,'realtime_paced':a.realtime,'done':done,
            'time_to_first_partial_wall':(first_partial['_received_at']-t0) if first_partial else 0,
            'time_to_first_commit_wall':(first_commit['_received_at']-t0) if first_commit else 0,
            'time_to_final_wall':final_wall,
            # Realtime input EOF occurs at approximately the manifest duration;
            # this residual is input-relative finalization latency plus harness/pacing jitter.
            'time_to_final_after_input_wall':max(0.0,final_wall-row.get('duration',0)),
            'partials':len(partials),'commits':len(commits),'replaces':len(replaces),'replace_edit_distance':replace_edit_distance,
            'overflow_events':sum(1 for e in evs if e.get('type')=='overflow'),
            'partial_edit_total':sum(edits),'partial_edit_mean':sum(edits)/max(1,len(edits)),
            'error':done.get('error') if done else 'timeout'})
        print(f"{ix}/{len(rows)}")
    send({'type':'shutdown'}); proc.stdin.close(); proc.wait(timeout=5)
    valid=[r for r in results if r.get('done') and not r['done'].get('error')]
    valid_speech=[r for r in valid if r.get('bucket')!='non-speech control']
    valid_non_speech=[r for r in valid if r.get('bucket')=='non-speech control']
    def agg(xs):
        z=xs
        return {'n':len(z),'ttfp_p50':pct([r['time_to_first_partial_wall'] for r in z if r['time_to_first_partial_wall']],50),'ttfp_p95':pct([r['time_to_first_partial_wall'] for r in z if r['time_to_first_partial_wall']],95),'ttf_p50':pct([r['time_to_final_wall'] for r in z],50),'ttf_p95':pct([r['time_to_final_wall'] for r in z],95),'ttfa_p50':pct([r['time_to_final_after_input_wall'] for r in z],50),'ttfa_p95':pct([r['time_to_final_after_input_wall'] for r in z],95),'audio_rtf_p50':pct([(r['done'].get('realtime_factor',0) if r.get('done') else 0) for r in z],50),'partials_mean':statistics.mean([r['partials'] for r in z]) if z else 0,'partial_edit_mean':statistics.mean([r['partial_edit_mean'] for r in z]) if z else 0,'replaces_total':sum(r['replaces'] for r in z),'replace_edit_total':sum(r.get('replace_edit_distance',0) for r in z),'replace_corrected_rows':sum(r.get('replace_edit_distance',0)>0 for r in z),'wer_ci95':bootstrap_ci([r.get('wer',0) for r in z]),'ttfp_mean_ci95':bootstrap_ci([r['time_to_first_partial_wall'] for r in z if r['time_to_first_partial_wall']]),'ttf_mean_ci95':bootstrap_ci([r['time_to_final_wall'] for r in z]),'ttfa_mean_ci95':bootstrap_ci([r['time_to_final_after_input_wall'] for r in z]),'overflow_rows':sum(r['overflow_events']>0 for r in z),'wer':sum(r.get('wer',0) for r in z)/max(1,len(z)),'first_missing':sum(bool(r.get('first_missing')) for r in z),'last_missing':sum(bool(r.get('last_missing')) for r in z),'empty_hyp':sum(bool(r.get('empty_hyp')) for r in z)}
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    (out/'results.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in results))
    summary={'rows':len(results),'valid':len(valid),'simulated_input':True,'not_microphone':True,'note':'injected files are paced by the test harness and are not genuine microphone latency','gain_mode':a.gain_mode,'low_cpu':a.low_cpu,'threads':a.threads,'vad_dynamic':a.vad_dynamic,'vad_on':a.vad_on,'vad_off':a.vad_off,'realtime_paced':a.realtime,'overall':agg(valid_speech),'non_speech':agg(valid_non_speech),'by_lang':{k:agg([r for r in valid if r['lang']==k]) for k in sorted({r['lang'] for r in valid})},'stderr':''.join(errors)}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'rows':len(results),'valid':len(valid),'ttf_p50':summary['overall']['ttf_p50'],'out':str(out)},indent=2))
if __name__=='__main__': main()
