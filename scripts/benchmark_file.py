#!/usr/bin/env python3
"""Run fixed file-mode benchmarks through tiny-bridge and write raw + aggregate artifacts."""
import argparse, atexit, difflib, json, platform, random, re, statistics, subprocess, sys, threading, time
from collections import Counter, defaultdict
from pathlib import Path

MODEL_SHA = "78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69"
VAD_SHA = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"
PARA_SHA = "0a1d94dd4580a67ba3a38946ff66681e2640bf02e411604410a12b6103896ac9"
PUNCT_RE = re.compile(r"[\.,!\?;:«»\"'()\[\]{}—–-]", re.UNICODE)
WORD_RE = re.compile(r"[\w]+(?:['’][\w]+)?", re.UNICODE)
NUM_RE = re.compile(r"\d+(?:[\.,]\d+)?")

def words(s, punctuation_aware=False):
    s = s.lower().replace("ё", "е")
    if not punctuation_aware: s = PUNCT_RE.sub(" ", s)
    return WORD_RE.findall(s)

def lev(a, b):
    if len(a) < len(b): a, b = b, a
    prev = list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1): cur.append(min(prev[j]+1,cur[-1]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]

PERCENT_TOKENS = {"percent", "percents", "процент", "процента", "процентов", "відсоток", "відсотка", "відсотків"}

def alignment_words(s):
    # First/last deletion is an audio-loss metric, not an inverse-text-
    # normalization penalty. Treat the percent sign and common spoken percent
    # words as one alignment token; primary WER remains unchanged and still
    # penalizes formatting differences.
    s = s.lower().replace("ё", "е").replace("%", " percent ")
    return ["percent" if x in PERCENT_TOKENS else x for x in WORD_RE.findall(PUNCT_RE.sub(" ", s))]

def err_rate(ref, hyp, punct=False):
    r, h = words(ref,punct), words(hyp,punct)
    return lev(r,h)/max(1,len(r)), len(r), lev(r,h)

def norm_join(s): return " ".join(words(s))

def first_last(ref, hyp):
    r,h=alignment_words(ref),alignment_words(hyp)
    first_missing = False; last_missing = False
    if r and h:
        for tag,i1,i2,j1,j2 in difflib.SequenceMatcher(None,r,h,autojunk=False).get_opcodes():
            if i1 <= 0 < i2 and tag == "delete": first_missing = True
            if i1 <= len(r)-1 < i2 and tag == "delete": last_missing = True
    return {"first_missing": first_missing, "last_missing": last_missing, "empty_hyp": not bool(h)}

def digit_stats(ref, hyp):
    r=NUM_RE.findall(ref.replace(",",".")); h=NUM_RE.findall(hyp.replace(",","."))
    rd=re.sub(r"\D","",ref); hd=re.sub(r"\D","",hyp)
    content=None
    if rd: content=max(0.0,1.0-lev(list(rd),list(hd))/len(rd))
    return {"digit_ref":len(r),"digit_exact":sum((Counter(r)&Counter(h)).values()),"digit_content_accuracy":content}

def joined_word_text(ws):
    out=""
    for w in ws:
        text=w.get("text","")
        if text in ("\n","\n\n"):
            out=out.rstrip(" ")+text
            continue
        if out and not w.get("join") and not out.endswith("\n"): out+=" "
        out+=text
    return out.strip()

def proper_stats(row, hyp):
    names=row.get("proper_names") or []
    hn=" "+norm_join(hyp)+" "
    exact=sum(1 for name in names if (" "+norm_join(str(name))+" ") in hn)
    return {"proper_ref":len(names),"proper_exact":exact}

def bootstrap_ci(values, iterations=1000, seed=17):
    vals=list(values)
    if not vals: return [0.0,0.0]
    rng=random.Random(seed)
    means=[]
    n=len(vals)
    for _ in range(iterations):
        means.append(sum(vals[rng.randrange(n)] for _ in range(n))/n)
    means.sort()
    return [means[int(0.025*(iterations-1))],means[int(0.975*(iterations-1))]]

def duplicate_score(hyp):
    w=words(hyp); reps=0
    for n in (2,3):
        for i in range(len(w)-2*n+1):
            if w[i:i+n]==w[i+n:i+2*n]: reps += 1
    return reps

def read_events(proc, events, errors):
    threading.Thread(target=lambda: errors.extend(proc.stderr.readlines()), daemon=True).start()
    for line in proc.stdout:
        try: events.append(json.loads(line))
        except Exception: pass

def proc_stats(pid):
    try:
        st=Path(f"/proc/{pid}/status").read_text()
        def val(k):
            m=re.search(rf"^{k}:\s*(\d+)",st,re.M); return int(m.group(1)) if m else 0
        return {"rss_kib":val("VmRSS"),"threads":val("Threads")}
    except Exception: return {"rss_kib":0,"threads":0}

def start_rss_sampler(pid, samples, stop):
    def loop():
        while not stop[0]:
            samples.append(proc_stats(pid))
            time.sleep(0.1)
    t=threading.Thread(target=loop,daemon=True); t.start(); return t

def pct(xs,p):
    if not xs: return 0
    xs=sorted(xs); k=(len(xs)-1)*p/100; lo=int(k); hi=min(lo+1,len(xs)-1); f=k-lo
    return xs[lo]*(1-f)+xs[hi]*f

def hardware_info():
    cpu = ""
    try:
        for line in open("/proc/cpuinfo", encoding="utf8", errors="ignore"):
            if line.startswith("model name"):
                cpu = line.split(":",1)[1].strip(); break
    except Exception: pass
    return {"platform": platform.platform(), "python": platform.python_version(), "cpu": cpu, "logical_cpus": os_cpu_count()}

def os_cpu_count():
    try:
        import os
        return os.cpu_count() or 0
    except Exception: return 0

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--bridge",default="bridge/target/release/tiny-bridge")
    ap.add_argument("--models",default="models")
    ap.add_argument("--out",required=True)
    ap.add_argument("--split",choices=["all","dev","heldout"],default="dev")
    ap.add_argument("--variant",default="",help="optional exact manifest variant filter")
    ap.add_argument("--lang")
    ap.add_argument("--limit",type=int,default=0)
    ap.add_argument("--beam",type=int,default=4)
    ap.add_argument("--gain-mode",choices=["off","vad"],default="off")
    ap.add_argument("--vad-on",type=float,default=0)
    ap.add_argument("--vad-off",type=float,default=0)
    ap.add_argument("--hotwords",default="")
    ap.add_argument("--context-score",type=float,default=0.0)
    ap.add_argument("--vad-dynamic",action="store_true")
    a=ap.parse_args()
    rows=[json.loads(x) for x in open(a.manifest,encoding="utf8")]
    if a.split!="all": rows=[r for r in rows if r.get("split")==a.split]
    if a.variant: rows=[r for r in rows if r.get("variant")==a.variant]
    if a.lang: rows=[r for r in rows if r.get("lang")==a.lang]
    if a.limit: rows=rows[:a.limit]
    if not rows: raise SystemExit("no rows selected")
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
    events=[]; stderr=[]
    threading.Thread(target=read_events,args=(proc,events,stderr),daemon=True).start()
    def send(x): proc.stdin.write(json.dumps(x,ensure_ascii=False,separators=(",",":"))+"\n"); proc.stdin.flush()
    start_stats=proc_stats(proc.pid)
    rss_samples=[]; rss_stop=[False]
    start_rss_sampler(proc.pid,rss_samples,rss_stop)
    load_cmd={"type":"load","model":str(m/"en-ru-uk.tzf"),"vad":str(m/"silero_vad.onnx"),"para":str(m/"tinypar.tpar"),"model_sha256":MODEL_SHA,"vad_sha256":VAD_SHA,"para_sha256":PARA_SHA,"threads":4}
    if a.vad_on or a.vad_off: load_cmd.update({"vad_on":a.vad_on,"vad_off":a.vad_off})
    if a.vad_dynamic: load_cmd["vad_dynamic"]=True
    send(load_cmd)
    deadline=time.time()+10
    while time.time()<deadline and not any(e.get("type")=="loaded" for e in events): time.sleep(.01)
    if not any(e.get("type")=="loaded" for e in events): raise SystemExit("model load failed")
    results=[]; base_ix=len(events)
    for ix,row in enumerate(rows,1):
        req=1000+ix
        t0=time.time()
        send({"type":"file","request":req,"path":row["path"],"lang":row["lang"],"beam":a.beam,"gain_mode":a.gain_mode,"hotwords":[x.strip() for x in a.hotwords.split(",") if x.strip()],"context_score":a.context_score})
        deadline=time.time()+max(30,row.get("duration",10)*4+10)
        done=None
        while time.time()<deadline:
            ds=[e for e in events if e.get("type")=="done" and e.get("request")==req]
            errs=[e for e in events if e.get("type")=="error" and e.get("request")==req]
            if ds: done=ds[-1]; break
            if errs: done={"error":errs[-1].get("message","")}; break
            time.sleep(.01)
        evs=events[base_ix:]; base_ix=len(events)
        allwords=[]
        for e in evs:
            if e.get("request")!=req: continue
            if e.get("type")=="commit": allwords.extend(e.get("words",[]))
            elif e.get("type")=="replace": allwords=list(e.get("words",[]))
        hyp=re.sub(r"\s+"," ",joined_word_text(allwords)).strip()
        wer,refn,edit=err_rate(row["ref"],hyp)
        werp,_,_=err_rate(row["ref"],hyp,True)
        cer=lev(list(norm_join(row["ref"])),list(norm_join(hyp)))/max(1,len(list(norm_join(row["ref"]))))
        ds=digit_stats(row["ref"],hyp); fl=first_last(row["ref"],hyp)
        speechwords=[w for w in allwords if w.get("text") not in ("\n","\n\n")]
        mono=all(w.get("start",0)>=0 and w.get("end",0)>=w.get("start",0) for w in speechwords)
        # strict monotonic nondecreasing starts on speech words; newline pseudo-words are formatting metadata.
        mono = mono and all(speechwords[i].get("start",0)+1e-4>=speechwords[i-1].get("start",0) for i in range(1,len(speechwords)))
        res={**row,"request":req,"hyp":hyp,"error":done.get("error","") if done else "timeout","cancelled":done.get("cancelled",False) if done else True,
             "audio":done.get("audio",0) if done else 0,"elapsed":done.get("elapsed",time.time()-t0) if done else time.time()-t0,
             "rtf":done.get("realtime_factor",0) if done else 0,"wer":wer,"cer":cer,"wer_punct":werp,"ref_words":refn,"edit_errors":edit,
             **ds,**proper_stats(row,hyp),**fl,"duplicate_pairs":duplicate_score(hyp),"timestamp_monotonic":mono,"words":allwords}
        results.append(res)
        if ix%25==0: print(f"{ix}/{len(rows)}",file=sys.stderr)
    rss_stop[0]=True
    end_stats=proc_stats(proc.pid)
    try:
        send({"type":"shutdown"}); proc.stdin.close(); proc.wait(timeout=5)
    except Exception: proc.kill()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    with open(out/"results.jsonl","w",encoding="utf8") as f:
        for r in results: f.write(json.dumps(r,ensure_ascii=False)+"\n")
    valid=[r for r in results if not r["error"]]
    def agg(rs):
        return {"n":len(rs),"wer":sum(r["wer"] for r in rs)/max(1,len(rs)),"cer":sum(r["cer"] for r in rs)/max(1,len(rs)),
                "wer_punct":sum(r["wer_punct"] for r in rs)/max(1,len(rs)),"digit_accuracy":sum(r["digit_exact"] for r in rs)/max(1,sum(r["digit_ref"] for r in rs)),
                "digit_content_accuracy":statistics.mean([r["digit_content_accuracy"] for r in rs if r.get("digit_content_accuracy") is not None]) if any(r.get("digit_content_accuracy") is not None for r in rs) else None,
                "first_missing":sum(r["first_missing"] for r in rs),"last_missing":sum(r["last_missing"] for r in rs),"empty_hyp":sum(r["empty_hyp"] for r in rs),
                "proper_name_accuracy":sum(r["proper_exact"] for r in rs)/max(1,sum(r["proper_ref"] for r in rs)),
                "proper_ref":sum(r["proper_ref"] for r in rs),"proper_exact":sum(r["proper_exact"] for r in rs),
                "duplicate_pairs":sum(r["duplicate_pairs"] for r in rs),"timestamp_bad":sum(not r["timestamp_monotonic"] for r in rs),
                "wer_ci95":bootstrap_ci([r["wer"] for r in rs]),"cer_ci95":bootstrap_ci([r["cer"] for r in rs]),
                "rtf_p50":pct([r["rtf"] for r in rs],50),"rtf_p95":pct([r["rtf"] for r in rs],95),"elapsed_p50":pct([r["elapsed"] for r in rs],50),"elapsed_p95":pct([r["elapsed"] for r in rs],95)}
    valid_speech=[r for r in valid if r.get("bucket")!="non-speech control"]
    valid_non_speech=[r for r in valid if r.get("bucket")=="non-speech control"]
    buckets=defaultdict(list)
    for r in valid: buckets[(r["lang"],r["bucket"],r["variant"])].append(r)
    summary={"manifest":a.manifest,"hardware":hardware_info(),"normalization":"lowercase, ё→е, punctuation stripped for primary WER/CER; punctuation-aware secondary keeps punctuation characters; exact digit metric compares raw digit substrings; digit_content_accuracy compares only digit characters and ignores grouping/spacing; proper-name accuracy is contiguous normalized phrase matching; first/last deletion alignment normalizes percent sign/word forms","model_sha256":MODEL_SHA,"gain_mode":a.gain_mode,"hotwords":a.hotwords,"context_score":a.context_score,"vad_on":a.vad_on or None,"vad_off":a.vad_off or None,"vad_dynamic":a.vad_dynamic,"rows":len(results),"valid":len(valid),"errors":len(results)-len(valid),"overall":agg(valid_speech),"non_speech":agg(valid_non_speech),
             "by_lang":{k:agg([r for r in valid if r["lang"]==k]) for k in sorted({r["lang"] for r in valid})},
             "by_bucket":{"|".join(k):agg(v) for k,v in sorted(buckets.items())},
             "process":{"start":start_stats,"end":end_stats,"rss_delta_kib":end_stats["rss_kib"]-start_stats["rss_kib"],"rss_peak_kib":max([x["rss_kib"] for x in rss_samples] or [end_stats["rss_kib"]]),"threads_peak":max([x["threads"] for x in rss_samples] or [end_stats["threads"]])},
             "stderr":"".join(stderr)}
    (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"rows":len(results),"valid":len(valid),"wer":summary["overall"]["wer"],"cer":summary["overall"]["cer"],"rtf_p50":summary["overall"]["rtf_p50"],"rss_delta_kib":summary["process"]["rss_delta_kib"],"out":str(out)},ensure_ascii=False,indent=2))
if __name__=="__main__": main()
