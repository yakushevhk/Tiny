#!/usr/bin/env python3
"""Generate a small synthetic codec/clipping/echo robustness corpus with licensed Piper voices.

This is a fixed stress/evaluation corpus, not training data and not a natural-human-speech corpus.
"""
import argparse, concurrent.futures, hashlib, json, os
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_edge_corpus import VOICES, text_for, synth, convert, duration, audio_stats, run

def convert_degraded(job):
    src,dst,variant,dur=job
    dst=Path(dst)
    if dst.exists(): return str(dst)
    base=["ffmpeg","-y","-v","error","-i",str(src)]
    if variant=="clean":
        run(base+["-af","volume=1.0","-ar","16000","-ac","1",str(dst)])
    elif variant=="clip":
        # Deliberately overdriven then limited speech: a clipping stress case, not a normalizer.
        run(base+["-af","volume=10dB,alimiter=limit=0.70:level=false","-ar","16000","-ac","1",str(dst)])
    elif variant=="echo":
        run(base+["-af","aecho=0.8:0.65:55|110:0.32|0.18","-ar","16000","-ac","1",str(dst)])
    elif variant=="opus16k":
        run(base+["-ar","16000","-ac","1","-c:a","libopus","-b:a","16k",str(dst)])
    else: raise ValueError(variant)
    return str(dst)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",default="/tmp/tiny-degradation-corpus")
    ap.add_argument("--voice-dir",default="/tmp/piper-voices")
    ap.add_argument("--workers",type=int,default=max(2,min(8,(os.cpu_count() or 2)//2)))
    a=ap.parse_args()
    out=Path(a.out); audio=out/"audio"; audio.mkdir(parents=True,exist_ok=True)
    voice_dir=Path(a.voice_dir)
    missing=[str(voice_dir/v[x]) for v in VOICES.values() for x in ("model","config") if not (voice_dir/v[x]).exists()]
    if missing: raise SystemExit("missing pinned Piper voices: "+", ".join(missing[:4]))
    buckets=["fast conversational","tongue_twister","digits_money"]
    jobs=[]; metas=[]
    for lang in ["ru","en","uk"]:
        for i in range(4):
            for bi,bucket in enumerate(buckets):
                text=text_for(lang,bucket,200+i*len(buckets)+bi)
                base=f"deg-{lang}-{i}{bi}"
                tmp=audio/(base+".base.wav")
                jobs.append((lang,voice_dir,text,tmp))
                metas.append((lang,i,bucket,text,base,tmp))
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex: list(ex.map(synth,jobs,chunksize=1))
    variants=["clean","clip","echo","opus16k"]
    cjobs=[]; rows=[]
    for lang,i,bucket,text,base,tmp in metas:
        dur=duration(tmp)
        for variant in variants:
            vid=f"{base}-{variant}"
            ext=".opus" if variant=="opus16k" else ".wav"
            dst=audio/(vid+ext)
            cjobs.append((tmp,dst,variant,dur))
            rows.append({"id":vid,"path":str(dst),"lang":lang,"ref":text,"bucket":bucket,"variant":variant,
                "split":"stress","voice":"piper:"+VOICES[lang]["speaker"],"voice_license":VOICES[lang]["license"],
                "synthetic":True,"degradation":variant,"duration":round(dur,3)})
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex: list(ex.map(convert_degraded,cjobs,chunksize=1))
    for r in rows:
        peak,rms=audio_stats(r["path"])
        r["peak_dbfs"]=peak; r["rms_dbfs"]=rms
    for _,_,_,_,_,tmp in metas: tmp.unlink(missing_ok=True)
    with open(out/"manifest.jsonl","w",encoding="utf8") as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
    digest=hashlib.sha256("\n".join(json.dumps(r,ensure_ascii=False,sort_keys=True) for r in rows).encode()).hexdigest()
    (out/"MANIFEST.sha256").write_text(digest+"\n")
    print(json.dumps({"rows":len(rows),"out":str(out),"manifest_sha256":digest},ensure_ascii=False,indent=2))
if __name__=="__main__": main()
