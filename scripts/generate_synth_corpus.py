#!/usr/bin/env python3
"""Generate a deterministic synthetic speech benchmark corpus with eSpeak NG.

The corpus is generated locally and is not committed. eSpeak NG is an open-source TTS tool;
these are synthetic voices, not recordings of people. Ukrainian uses a Russian eSpeak voice proxy
because this eSpeak-ng build has no Ukrainian voice; mark those rows as stress fixtures, not a
representative Ukrainian speaker benchmark.
"""
import argparse, concurrent.futures, hashlib, json, os, subprocess
from pathlib import Path

NAMES = {
    "ru": ["Артём Ветров", "Мила Соколова", "Лев Краснов", "Ася Морозова", "Тимур Северин"],
    "en": ["Amber Vale", "Milo Sanders", "Nora Feld", "Theo March", "Iris Nolan"],
    "uk": ["Орест Вітров", "Міла Соколова", "Лев Краснов", "Ася Морозова", "Тимур Сіверин"],
}
BRANDS = ["WiFi", "GitHub", "YouTube", "Nokia", "Samsung"]
ACR = {
    "ru": ["USB", "PDF", "API", "GPS", "HTML"],
    "en": ["USB", "PDF", "API", "GPS", "HTML"],
    "uk": ["USB", "PDF", "API", "GPS", "HTML"],
}

VOICES = {
    "ru": {"model":"ru_RU-dmitri-medium.onnx","config":"ru_RU-dmitri-medium.onnx.json","license":"MIT (rhasspy/piper-voices repository metadata)","speaker":"dmitri"},
    "en": {"model":"en_US-libritts_r-medium.onnx","config":"en_US-libritts_r-medium.onnx.json","license":"MIT (rhasspy/piper-voices repository metadata); LibriTTS-R source data CC BY 4.0","speaker":"libritts_r"},
    "uk": {"model":"uk_UA-lada-medium.onnx","config":"uk_UA-lada-medium.onnx.json","license":"MIT (rhasspy/piper-voices repository metadata)","speaker":"lada"},
}
ESPEAK_VOICE = {"ru":"ru","en":"en-us","uk":"ru"}

def t(lang, kind, i):
    n = 10 + i * 37 % 900
    cents = i * 17 % 99
    name = NAMES[lang][i % 5]
    brand = BRANDS[i % len(BRANDS)]
    acr = ACR[lang][i % 5]
    if lang == "ru":
        rows = {
            "digits": f"Назови число {n}, затем {n + 431} и ещё раз {i % 10}.",
            "money": f"Сумма заказа {n} рублей {cents:02d} копеек, скидка {i % 20 + 1} процентов.",
            "date": f"Встреча назначена на {i % 28 + 1} марта две тысячи двадцать седьмого года в {i % 12 + 1} часов.",
            "name": f"{name} сказал, что {brand} работает лучше после обновления.",
            "acronym": f"Файл {acr} лежит в папке {brand}, а номер версии {n}.",
            "code": f"Ну короче, этот ticket надо закрыть до пятницы, потом сделать deploy.",
            "filler": f"Ну, эээ, наверное, давай сделаем это завтра, да, точно завтра.",
            "pause": f"Сначала подожди. Потом скажи номер {n}. В самом конце повтори его.",
            "short": "Так. Да. Нет. Хорошо. Спасибо.",
            "long": f"Сегодня утром {name} долго объяснял, почему документ с номером {n} нельзя отправлять без проверки.",
        }
    elif lang == "uk":
        rows = {
            "digits": f"Назви число {n}, потім {n + 431} і ще раз {i % 10}.",
            "money": f"Сума замовлення {n} гривень {cents:02d} копійок, знижка {i % 20 + 1} відсотків.",
            "date": f"Зустріч призначено на {i % 28 + 1} березня дві тисячі двадцять сьомого року о {i % 12 + 1} годині.",
            "name": f"{name} сказав, що {brand} працює краще після оновлення.",
            "acronym": f"Файл {acr} лежить у теці {brand}, а номер версії {n}.",
            "code": f"Ну отже, цей ticket треба закрити до п’ятниці, потім зробити deploy.",
            "filler": f"Ну, еее, мабуть, давай зробимо це завтра, так, точно завтра.",
            "pause": f"Спочатку зачекай. Потім скажи номер {n}. Наприкінці повтори його.",
            "short": "Так. Так. Ні. Добре. Дякую.",
            "long": f"Сьогодні вранці {name} довго пояснював, чому документ з номером {n} не можна надсилати без перевірки.",
        }
    else:
        rows = {
            "digits": f"Say the number {n}, then {n + 431}, and once more {i % 10}.",
            "money": f"The order total is {n} dollars and {cents:02d} cents, with a {i % 20 + 1} percent discount.",
            "date": f"The meeting is scheduled for March {i % 28 + 1}, twenty twenty seven, at {i % 12 + 1} o'clock.",
            "name": f"{name} said that {brand} works better after the update.",
            "acronym": f"The {acr} file is in the {brand} folder, and the version number is {n}.",
            "code": f"Well, basically, this ticket must close before Friday, then we deploy.",
            "filler": f"Well, uh, maybe, let us do it tomorrow, yes, definitely tomorrow.",
            "pause": f"First wait. Then say number {n}. At the very end repeat it.",
            "short": "So. Yes. No. Good. Thanks.",
            "long": f"This morning {name} explained at length why document number {n} cannot be sent without review.",
        }
    return rows[kind]

def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def synthesize(job):
    lang, voice_dir, text, tmp, engine = job
    tmp = Path(tmp)
    if tmp.exists(): return str(tmp)
    if engine == "piper":
        model = voice_dir/VOICES[lang]["model"]
        config = voice_dir/VOICES[lang]["config"]
        with open(tmp, "wb") as f:
            subprocess.run(["piper","-m",str(model),"-c",str(config),"-f",str(tmp)], input=text.encode(), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        subprocess.run(["espeak-ng","-v",ESPEAK_VOICE[lang],"-s","145","-w",str(tmp),text], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return str(tmp)

def convert_variant(job):
    tmp, dst, vname, args, base_duration = job
    dst = Path(dst)
    if dst.exists(): return str(dst)
    cmd = ["ffmpeg","-y","-v","error","-i",str(tmp)]
    if vname == "noise20db":
        cmd += ["-filter_complex",f"[0:a]volume=1.0[s];anoisesrc=color=white:amplitude=0.012:seed=7:duration={base_duration:.3f}[n];[s][n]amix=inputs=2:normalize=0","-ar","16000","-ac","1","-t",f"{base_duration:.3f}"]
    else:
        cmd += args
    cmd += [str(dst)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return str(dst)

def wav_info(path):
    p = subprocess.run(["ffprobe","-v","error","-show_entries","format=duration","-of","default=nw=1:nk=1",str(path)], check=True, capture_output=True, text=True)
    return float(p.stdout.strip() or 0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="benchmark/corpus-synth")
    ap.add_argument("--voice-dir", default="benchmark/tts-voices")
    ap.add_argument("--engine", choices=["piper","espeak"], default="piper")
    ap.add_argument("--per-lang", type=int, default=75, help="base utterances per language before variants; default yields 900 rows")
    ap.add_argument("--workers", type=int, default=max(2,min(8,(os.cpu_count() or 2)//2)))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); audio = out/"audio"; audio.mkdir(parents=True, exist_ok=True)
    voice_dir=Path(a.voice_dir)
    if a.engine == "piper":
        missing=[str(voice_dir/v[x]) for v in VOICES.values() for x in ("model","config") if not (voice_dir/v[x]).exists()]
        if missing: raise SystemExit("missing Piper voices; run scripts/download_tts_voices.py first: "+", ".join(missing[:3]))
    kinds = ["digits","money","date","name","acronym","code","filler","pause","short","long"]
    base_jobs=[]; metas=[]
    count=0
    for lang in ["ru","en","uk"]:
        for i in range(a.per_lang):
            kind = kinds[i % len(kinds)]
            text = t(lang, kind, i)
            base = f"{lang}-{i:03d}"
            tmp = audio/(base+".base.wav")
            base_jobs.append((lang,voice_dir,text,tmp,a.engine))
            metas.append((lang,i,kind,text,base,tmp))
            count += 1
            if a.limit and count >= ((a.limit+3)//4): break
        if a.limit and count >= ((a.limit+3)//4): break
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(synthesize,base_jobs,chunksize=1))
    variant_jobs=[]; row_jobs=[]
    for lang,i,kind,text,base,tmp in metas:
        base_duration = wav_info(tmp)
        variants = [
            ("clean16k", ["-ar","16000","-ac","1","-t",f"{base_duration:.3f}"]),
            ("opus32k", ["-ar","16000","-ac","1","-c:a","libopus","-b:a","32k","-t",f"{base_duration:.3f}"]),
            ("noise20db", []),
            ("rate441 stereo", ["-ar","44100","-ac","2","-t",f"{base_duration:.3f}"]),
        ]
        for vname,args in variants:
            vid = f"{base}-{vname.replace(' ','')}"
            ext = ".ogg" if vname == "opus32k" else ".wav"
            dst = audio/(vid+ext)
            variant_jobs.append((tmp,dst,vname,args,base_duration))
            row_jobs.append((lang,i,kind,text,vid,dst,vname))
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(convert_variant,variant_jobs,chunksize=1))
    rows=[]
    for lang,i,kind,text,vid,dst,vname in row_jobs:
        voice = VOICES[lang] if a.engine=="piper" else {"speaker":ESPEAK_VOICE[lang],"license":"eSpeak NG GPLv3 tool; synthetic output fixture"}
        row = {
            "id": vid, "path": str(dst), "lang": lang, "ref": text, "bucket": kind,
            "variant": vname, "split": "heldout" if i % 5 == 4 else "dev",
            "voice": f"{a.engine}:{voice['speaker']}", "voice_license": voice["license"], "synthetic": True,
            "duration": round(wav_info(dst), 3),
        }
        if a.engine=="espeak" and lang == "uk": row["voice_proxy"] = "ru"
        rows.append(row)
        Path(audio/(vid[:6]+".base.wav"))
    for _,_,_,_,_,tmp in metas: tmp.unlink(missing_ok=True)
    rows = rows[:a.limit] if a.limit else rows
    with open(out/"manifest.jsonl","w",encoding="utf8") as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
    digest = hashlib.sha256("\n".join(json.dumps(r,ensure_ascii=False,sort_keys=True) for r in rows).encode()).hexdigest()
    (out/"MANIFEST.sha256").write_text(digest+"\n")
    print(json.dumps({"rows":len(rows),"out":str(out),"manifest_sha256":digest,"engine":a.engine,"uk_voice_proxy":a.engine=="espeak"},ensure_ascii=False,indent=2))
if __name__ == "__main__": main()
