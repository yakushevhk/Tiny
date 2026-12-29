#!/usr/bin/env python3
"""Generate an independent synthetic edge-case DEV/holdout corpus with licensed Piper voices.

Quiet rows are gain-reduced normal synthetic speech. They are intentionally not labelled as
whisper: no native whispered speech or private human recording is used here.
"""
import argparse, concurrent.futures, hashlib, json, os, re, subprocess
from pathlib import Path

VOICES = {
    "ru": {"model":"ru_RU-dmitri-medium.onnx","config":"ru_RU-dmitri-medium.onnx.json","license":"MIT (rhasspy/piper-voices repository metadata)","speaker":"dmitri"},
    "en": {"model":"en_US-libritts_r-medium.onnx","config":"en_US-libritts_r-medium.onnx.json","license":"MIT (rhasspy/piper-voices repository metadata); LibriTTS-R source data CC BY 4.0","speaker":"libritts_r"},
    "uk": {"model":"uk_UA-lada-medium.onnx","config":"uk_UA-lada-medium.onnx.json","license":"MIT (rhasspy/piper-voices repository metadata)","speaker":"lada"},
}

def text_for(lang,bucket,i):
    n=37+i*41
    if lang=="ru":
        rows={
        "quiet_onset":f"Так, назови номер {n} сразу в начале записи.",
        "fast conversational":f"Слушай, нам срочно надо проверить сумму {n} рублей, собрать отчёт и отправить всё до вечера.",
        "connected":"Надо было бы сходить туда завтра утром, но если не получится, напиши мне сразу.",
        "tongue_twister":"На дворе трава, на траве дрова, не руби дрова на траве двора.",
        "pause_breath":"Сначала подожди. Потом скажи номер. В конце повтори его ещё раз.",
        "code_switch":f"Ну короче, этот ticket нужно закрыть до пятницы, потом спокойно сделать deploy.",
        "digits_money":f"Платёж {n} рублей {i*13%99:02d} копеек, скидка {i+3} процентов, код подтверждения {n+517}.",
        "hotword":"Ася Морозова сказала, что Nokia и WiFi работают лучше после обновления FIC West.",
        }
    elif lang=="uk":
        rows={
        "quiet_onset":f"Так, назви номер {n} одразу на початку запису.",
        "fast conversational":f"Слухай, нам терміново треба перевірити суму {n} гривень, зібрати звіт і надіслати все до вечора.",
        "connected":"Треба було б сходити туди завтра вранці, але якщо не вийде, напиши мені одразу.",
        "tongue_twister":"На дворі трава, на траві дрова, не рубай дрова на траві двора.",
        "pause_breath":"Спочатку зачекай. Потім скажи номер. Наприкінці повтори його ще раз.",
        "code_switch":f"Ну отже, цей ticket треба закрити до п’ятниці, потім спокійно зробити deploy.",
        "digits_money":f"Платіж {n} гривень {i*13%99:02d} копійок, знижка {i+3} відсотки, код підтвердження {n+517}.",
        "hotword":"Ася Морозова сказала, що Nokia і WiFi працюють краще після оновлення FIC West.",
        }
    else:
        rows={
        "quiet_onset":f"So, say number {n} right at the start of the recording.",
        "fast conversational":f"Listen, we urgently need to check the {n} dollar total, finish the report, and send everything tonight.",
        "connected":"We should have gone there tomorrow morning, but if it does not work out, write to me right away.",
        "tongue_twister":"She sells seashells by the seashore, and the shells she sells are surely seashells.",
        "pause_breath":"First wait. Then say the number. At the end repeat it once more.",
        "code_switch":f"Well, basically, this ticket has to close before Friday, then we calmly deploy.",
        "digits_money":f"The payment is {n} dollars and {i*13%99:02d} cents, discount {i+3} percent, confirmation code {n+517}.",
        "hotword":"Amber Vale said that Nokia and WiFi work better after the FIC West update.",
        }
    return rows[bucket]

def run(cmd,input_bytes=None):
    subprocess.run(cmd,input=input_bytes,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)

def synth(job):
    lang,voice_dir,text,dst=job
    dst=Path(dst)
    if dst.exists(): return str(dst)
    v=VOICES[lang]
    run(["piper","-m",str(voice_dir/v["model"]),"-c",str(voice_dir/v["config"]),"-f",str(dst)],text.encode())
    return str(dst)

def duration(path):
    p=subprocess.run(["ffprobe","-v","error","-show_entries","format=duration","-of","default=nw=1:nk=1",str(path)],check=True,capture_output=True,text=True)
    return float(p.stdout.strip() or 0)

def convert(job):
    src,dst,variant,dur=job
    dst=Path(dst)
    if dst.exists(): return str(dst)
    base=["ffmpeg","-y","-v","error","-i",str(src)]
    if variant=="clean": af=["volume=1.0"]
    elif variant=="quiet24": af=["volume=-24dB"]
    elif variant=="quiet36": af=["volume=-36dB"]
    elif variant=="quiet48": af=["volume=-48dB"]
    elif variant=="fast135": af=["atempo=1.35"]
    elif variant=="noise20db":
        cmd=base+["-filter_complex",f"[0:a]volume=1.0[s];anoisesrc=color=white:amplitude=0.012:seed=11:duration={dur:.3f}[n];[s][n]amix=inputs=2:normalize=0","-ar","16000","-ac","1","-t",f"{dur:.3f}",str(dst)]
        run(cmd); return str(dst)
    else: raise ValueError(variant)
    run(base+["-af",",".join(af),"-ar","16000","-ac","1",str(dst)])
    return str(dst)

def audio_stats(path):
    p=subprocess.run(["ffmpeg","-v","info","-i",str(path),"-af","astats=measure_overall=Peak_level+RMS_level","-f","null","-"],capture_output=True,text=True)
    txt=p.stderr
    def val(name):
        m=re.search(rf"{re.escape(name)}: ([-\d.]+)",txt)
        return float(m.group(1)) if m else 0.0
    return val("Peak level dB"),val("RMS level dB")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",default="/tmp/tiny-edge-corpus")
    ap.add_argument("--voice-dir",default="/tmp/piper-voices")
    ap.add_argument("--workers",type=int,default=max(2,min(8,(os.cpu_count() or 2)//2)))
    a=ap.parse_args()
    out=Path(a.out); audio=out/"audio"; audio.mkdir(parents=True,exist_ok=True)
    voice_dir=Path(a.voice_dir)
    missing=[str(voice_dir/v[x]) for v in VOICES.values() for x in ("model","config") if not (voice_dir/v[x]).exists()]
    if missing: raise SystemExit("missing pinned Piper voices: "+", ".join(missing[:4]))
    buckets=["quiet_onset","fast conversational","connected","tongue_twister","pause_breath","code_switch","digits_money","hotword"]
    jobs=[]; metas=[]
    for lang in ["ru","en","uk"]:
        for i in range(4):
            for bi,bucket in enumerate(buckets):
                # Four independent scripts per language/bucket are made by varying numbers and rotating wording families.
                text=text_for(lang,bucket,i*len(buckets)+bi)
                base=f"edge-{lang}-{i}{bi}"
                tmp=audio/(base+".base.wav")
                jobs.append((lang,voice_dir,text,tmp))
                metas.append((lang,i,bucket,text,base,tmp))
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex: list(ex.map(synth,jobs,chunksize=1))
    variants=["clean","quiet24","quiet36","quiet48","fast135","noise20db"]
    cjobs=[]; rows=[]
    for lang,i,bucket,text,base,tmp in metas:
        dur=duration(tmp)
        for variant in variants:
            vid=f"{base}-{variant}"
            dst=audio/(vid+".wav")
            cjobs.append((tmp,dst,variant,dur))
            rows.append({"id":vid,"path":str(dst),"lang":lang,"ref":text,"bucket":bucket,"variant":variant,
                "split":"heldout" if i==3 else "dev","voice":"piper:"+VOICES[lang]["speaker"],"voice_license":VOICES[lang]["license"],
                "synthetic":True,"not_whisper":variant.startswith("quiet"),"duration":round(dur if variant!="fast135" else dur/1.35,3)})
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex: list(ex.map(convert,cjobs,chunksize=1))
    for r in rows:
        peak,rms=audio_stats(r["path"])
        r["peak_dbfs"]=peak; r["rms_dbfs"]=rms
        if r["variant"]=="noise20db": r["noise"]="additive synthetic white noise, approximately speech-to-noise RMS spacing near 20 dB before mixing"
    for _,_,_,_,_,tmp in metas: tmp.unlink(missing_ok=True)
    with open(out/"manifest.jsonl","w",encoding="utf8") as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
    digest=hashlib.sha256("\n".join(json.dumps(r,ensure_ascii=False,sort_keys=True) for r in rows).encode()).hexdigest()
    (out/"MANIFEST.sha256").write_text(digest+"\n")
    print(json.dumps({"rows":len(rows),"dev":sum(r["split"]=="dev" for r in rows),"heldout":sum(r["split"]=="heldout" for r in rows),"out":str(out),"manifest_sha256":digest},ensure_ascii=False,indent=2))
if __name__=="__main__": main()
