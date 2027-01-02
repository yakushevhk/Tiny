#!/usr/bin/env python3
"""Generate a deterministic synthetic Russian robustness corpus.

All speech is locally synthesized with the pinned Piper Dmitri voice. Speed rows are
synthetic tempo perturbations and quiet rows are gain-reduced ordinary speech, not human
whisper. No human whisper claim is made: licensed/consented human whisper audio was not
available in this environment.
"""
import argparse, concurrent.futures, hashlib, json, os, platform, re, subprocess
from pathlib import Path

VOICE = {
    "model": "ru_RU-dmitri-medium.onnx",
    "config": "ru_RU-dmitri-medium.onnx.json",
    "speaker": "dmitri",
    "license": "MIT (rhasspy/piper-voices repository metadata); upstream voice-data provenance not further specified",
}

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def run(cmd,input_bytes=None):
    subprocess.run(cmd,input=input_bytes,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)

def synth(job):
    text,dst,voice_dir=job
    dst=Path(dst)
    if dst.exists(): return str(dst)
    run(["piper","-m",str(voice_dir/VOICE["model"]),"-c",str(voice_dir/VOICE["config"]),"-f",str(dst)],text.encode())
    return str(dst)

def duration(path):
    p=subprocess.run(["ffprobe","-v","error","-show_entries","format=duration","-of","default=nw=1:nk=1",str(path)],check=True,capture_output=True,text=True)
    return float(p.stdout.strip() or 0)

def convert(job):
    src,dst,variant,dur=job
    dst=Path(dst)
    if dst.exists(): return str(dst)
    base=["ffmpeg","-y","-v","error","-i",str(src)]
    if variant=="clean16k":
        cmd=base+["-af","volume=1.0","-ar","16000","-ac","1",str(dst)]
    elif variant.startswith("fast"):
        speed=float(variant[4:])/100.0
        cmd=base+["-af",f"atempo={speed}","-ar","16000","-ac","1",str(dst)]
    elif variant.startswith("quiet"):
        gain=variant.replace("quiet","")
        cmd=base+["-af",f"volume=-{gain}dB","-ar","16000","-ac","1",str(dst)]
    elif variant.startswith("noise"):
        amp={"noise15":"0.022","noise25":"0.006"}[variant]
        cmd=base+["-filter_complex",f"[0:a]volume=1.0[s];anoisesrc=color=white:amplitude={amp}:seed=23:duration={dur:.3f}[n];[s][n]amix=inputs=2:normalize=0","-ar","16000","-ac","1","-t",f"{dur:.3f}",str(dst)]
    elif variant=="rate8k":
        cmd=base+["-ar","8000","-ac","1",str(dst)]
    elif variant=="rate24k":
        cmd=base+["-ar","24000","-ac","1",str(dst)]
    elif variant=="rate441stereo":
        cmd=base+["-ar","44100","-ac","2",str(dst)]
    else:
        raise ValueError(variant)
    run(cmd)
    return str(dst)

def audio_stats(path):
    p=subprocess.run(["ffmpeg","-v","info","-i",str(path),"-af","astats=measure_overall=Peak_level+RMS_level","-f","null","-"],capture_output=True,text=True)
    txt=p.stderr
    def val(name):
        m=re.search(rf"{re.escape(name)}: ([-\d.]+)",txt)
        return float(m.group(1)) if m else 0.0
    return val("Peak level dB"),val("RMS level dB")

def scripts():
    rows=[]
    def add(bucket,ref,names=None,entities=None):
        rows.append({"bucket":bucket,"ref":ref,"proper_names":names or [],"entities":entities or []})
    add("rapid conversational","Слушай, нам срочно нужно проверить сумму 486 рублей, переслать отчёт Асе Морозовой и закрыть задачу до 7 вечера.",["Асе Морозовой"])
    add("rapid conversational","Давай быстро уточним у Никиты Волкова, почему платёж на 2300 рублей ещё не подтверждён банком.",["Никиты Волкова"])
    add("rapid conversational","Нужно сегодня же созвониться с Марией Ким, сверить 125 позиций и отправить исправленную накладную.",["Марией Ким"])
    add("rapid conversational","Павел Орлов просит срочно пересчитать скидку в 17 процентов и не задерживать выпуск новой версии.",["Павел Орлов"])
    add("proper names","Ася Морозова сказала, что Nokia и WiFi работают лучше после обновления FIC West.",["Ася Морозова","Nokia","WiFi","FIC West"],["Nokia","WiFi","FIC West"])
    add("proper names","Елена Соколова передала письмо Владимиру Акимову из Казани и попросила сохранить фамилию без ошибок.",["Елена Соколова","Владимир Акимов","Казани"])
    add("proper names","Игорь Юнусов сравнил Samsung Galaxy, MacBook и Microsoft Surface во время короткого технического обзора.",["Игорь Юнусов","Samsung Galaxy","MacBook","Microsoft Surface"],["Samsung","Galaxy","MacBook","Microsoft","Surface"])
    add("proper names","Ольга Зарубина уточнила, что Docker, GitHub и TinyASR должны быть написаны точно так же, как в документации.",["Ольга Зарубина","Docker","GitHub","TinyASR"],["Docker","GitHub","TinyASR"])
    add("tongue twister","На дворе трава, на траве дрова, не руби дрова на траве двора.")
    add("tongue twister","Шла Саша по шоссе и сосала сушку.")
    add("code switch","Ну короче, этот ticket нужно закрыть до пятницы, потом спокойно сделать deploy и не сломать rollback.",[],["ticket","deploy","rollback"])
    add("code switch","Проверь pull request, добавь unit test и потом напиши короткий release note для команды.",[],["pull request","unit test","release note"])
    add("quiet onset","Так, сразу в начале записи назови номер 137 и не теряй первое слово.")
    add("quiet onset","Ну, если начало совсем тихое, всё равно назови код 241 в первой секунде.")
    add("digits money dates","5 марта 2027 года платёж составит 1205 рублей 40 копеек.")
    add("digits money dates","Запиши телефон 8 900 123 45 67 и встречу в 14:30.")
    return rows

def variant_duration(dur,variant):
    if variant.startswith("fast"):
        return dur/(float(variant[4:])/100.0)
    return dur

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",default="/tmp/tiny-robustness-corpus")
    ap.add_argument("--voice-dir",default="/tmp/piper-voices")
    ap.add_argument("--workers",type=int,default=max(2,min(8,(os.cpu_count() or 2)//2)))
    a=ap.parse_args()
    out=Path(a.out); audio=out/"audio"; audio.mkdir(parents=True,exist_ok=True)
    voice_dir=Path(a.voice_dir)
    missing=[str(voice_dir/VOICE[x]) for x in ("model","config") if not (voice_dir/VOICE[x]).exists()]
    if missing: raise SystemExit("missing pinned Piper voice files: "+", ".join(missing))
    base_rows=scripts()
    jobs=[]; metas=[]
    for i,item in enumerate(base_rows):
        base=f"rob-ru-{i:02d}"
        tmp=audio/(base+".base.wav")
        jobs.append((item["ref"],tmp,voice_dir))
        metas.append((i,item,base,tmp))
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex: list(ex.map(synth,jobs,chunksize=1))
    variants=["clean16k","fast115","fast135","fast160","quiet24","quiet48","noise15","noise25","rate8k","rate24k","rate441stereo"]
    bucket_total={}
    bucket_seen={}
    for item in base_rows: bucket_total[item["bucket"]]=bucket_total.get(item["bucket"],0)+1
    cjobs=[]; rows=[]
    for i,item,base,tmp in metas:
        bucket_pos=bucket_seen.get(item["bucket"],0)
        bucket_seen[item["bucket"]]=bucket_pos+1
        split="heldout" if bucket_pos==bucket_total[item["bucket"]]-1 else "dev"
        dur=duration(tmp)
        for variant in variants:
            vid=f"{base}-{variant}"
            ext="wav"
            dst=audio/(vid+"."+ext)
            cjobs.append((tmp,dst,variant,variant_duration(dur,variant)))
            rows.append({"id":vid,"path":str(dst),"lang":"ru","ref":item["ref"],"bucket":item["bucket"],"variant":variant,
                "proper_names":item["proper_names"],"entities":item["entities"],
                "split":split,"voice":"piper:"+VOICE["speaker"],"voice_license":VOICE["license"],
                "synthetic":True,"human_whisper":False,"quiet_not_whisper":variant.startswith("quiet"),
                "speed_perturbation":variant.startswith("fast"),"sample_rate_variant":variant.startswith("rate"),
                "duration":round(variant_duration(dur,variant),3)})
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex: list(ex.map(convert,cjobs,chunksize=1))
    # Long non-speech controls: no reference text is expected. They are regression controls,
    # not tuning rows.
    for name,src in [("silence30","anullsrc=r=16000:cl=mono"),("whitenoise30","anoisesrc=color=white:amplitude=0.08:seed=29")]:
        dst=audio/(name+".wav")
        if not dst.exists(): run(["ffmpeg","-y","-v","error","-f","lavfi","-i",src,"-t","30",str(dst)])
        rows.append({"id":name,"path":str(dst),"lang":"ru","ref":"","bucket":"non-speech control","variant":name,
            "proper_names":[],"entities":[],"split":"heldout","voice":"none","voice_license":"not applicable: generated digital signal",
            "synthetic":True,"human_whisper":False,"duration":30.0})
    for r in rows:
        r["sha256"]=sha256(r["path"])
        if r["ref"]:
            peak,rms=audio_stats(r["path"])
            r["peak_dbfs"]=peak; r["rms_dbfs"]=rms
        if r["variant"].startswith("noise"):
            r["noise"]="additive synthetic white noise; level label is approximate and must not be treated as human/environmental acoustic noise"
    manifest=out/"manifest.jsonl"
    manifest.write_text("".join(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n" for r in rows),encoding="utf8")
    digest=sha256(manifest)
    (out/"manifest.sha256").write_text(digest+"  manifest.jsonl\n")
    meta={"generator":"scripts/generate_robustness_corpus.py","manifest_sha256":digest,"rows":len(rows),
        "speech":"100% synthetic Piper TTS; no human speech, private recordings, music, or proprietary audio",
        "split_policy":"speaker-script level, stratified one heldout script per bucket; all perturbation variants of a script stay in that script's split",
        "whisper":"No human whisper rows. Quiet rows are gain-reduced ordinary synthetic speech and fast rows are digital tempo perturbations.",
        "voice":{"name":"piper:"+VOICE["speaker"],"license":VOICE["license"],"model_sha256":sha256(voice_dir/VOICE["model"]),"config_sha256":sha256(voice_dir/VOICE["config"])},
        "environment":{"platform":platform.platform(),"python":platform.python_version()}}
    (out/"PROVENANCE.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"rows":len(rows),"manifest":str(manifest),"manifest_sha256":digest},indent=2))
if __name__=="__main__": main()
