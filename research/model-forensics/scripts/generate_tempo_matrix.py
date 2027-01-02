#!/usr/bin/env python3
"""Generate a small deterministic controlled-tempo Russian matrix.

This reuses the licensed synthetic Piper generation helpers in scripts/generate_robustness_corpus.py.
Rows are digitally tempo-perturbed synthetic speech, not naturally fast/slow human speech.
"""
import argparse, concurrent.futures, hashlib, importlib.util, json, os, platform, re, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("robustgen", ROOT / "scripts/generate_robustness_corpus.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)

VARIANTS = ["clean16k", "slow85", "slow70", "fast115", "fast160"]


def variant_duration(dur, variant):
    if variant.startswith("fast"):
        return dur / (float(variant[4:]) / 100.0)
    if variant.startswith("slow"):
        return dur / (float(variant[4:]) / 100.0)
    return dur


def run_quiet(cmd, input_bytes=None):
    subprocess.run(cmd, input=input_bytes, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def synth(job):
    text, dst, voice_dir = job
    dst = Path(dst)
    if dst.exists():
        return str(dst)
    run_quiet(["piper", "-m", str(voice_dir / gen.VOICE["model"]), "-c", str(voice_dir / gen.VOICE["config"]), "-f", str(dst)], text.encode())
    return str(dst)


def convert(job):
    src, dst, variant, dur = job
    dst = Path(dst)
    if dst.exists():
        return str(dst)
    base = ["ffmpeg", "-y", "-v", "error", "-i", str(src)]
    if variant == "clean16k":
        cmd = base + ["-af", "volume=1.0", "-ar", "16000", "-ac", "1", str(dst)]
    elif variant.startswith(("fast", "slow")):
        speed = float(variant[4:]) / 100.0
        cmd = base + ["-af", f"atempo={speed}", "-ar", "16000", "-ac", "1", str(dst)]
    else:
        raise ValueError(variant)
    run_quiet(cmd)
    return str(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/tiny-forensic-tempo-corpus")
    ap.add_argument("--voice-dir", default="/tmp/piper-voices")
    ap.add_argument("--workers", type=int, default=max(2, min(8, (os.cpu_count() or 2) // 2)))
    a = ap.parse_args()
    out = Path(a.out); audio = out / "audio"; audio.mkdir(parents=True, exist_ok=True)
    voice_dir = Path(a.voice_dir)
    base_rows = gen.scripts()
    jobs = []
    metas = []
    for i, item in enumerate(base_rows):
        base = f"tempo-ru-{i:02d}"
        tmp = audio / (base + ".base.wav")
        jobs.append((item["ref"], tmp, voice_dir))
        metas.append((i, item, base, tmp))
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(synth, jobs, chunksize=1))
    bucket_total = {}
    bucket_seen = {}
    for item in base_rows:
        bucket_total[item["bucket"]] = bucket_total.get(item["bucket"], 0) + 1
    rows = []
    cjobs = []
    for i, item, base, tmp in metas:
        pos = bucket_seen.get(item["bucket"], 0); bucket_seen[item["bucket"]] = pos + 1
        split = "heldout" if pos == bucket_total[item["bucket"]] - 1 else "dev"
        dur = gen.duration(tmp)
        for variant in VARIANTS:
            vid = f"{base}-{variant}"
            dst = audio / (vid + ".wav")
            vd = variant_duration(dur, variant)
            cjobs.append((tmp, dst, variant, vd))
            rows.append({"id": vid, "path": str(dst), "lang": "ru", "ref": item["ref"], "bucket": item["bucket"], "variant": variant,
                "proper_names": item["proper_names"], "entities": item["entities"], "split": split,
                "voice": "piper:" + gen.VOICE["speaker"], "voice_license": gen.VOICE["license"],
                "synthetic": True, "human_whisper": False, "digitally_tempo_perturbed": variant != "clean16k",
                "tempo_factor": (float(variant[4:]) / 100.0) if variant != "clean16k" else 1.0,
                "duration": round(vd, 3)})
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(convert, cjobs, chunksize=1))
    for r in rows:
        r["sha256"] = gen.sha256(r["path"])
        peak, rms = gen.audio_stats(r["path"])
        r["peak_dbfs"] = peak; r["rms_dbfs"] = rms
    manifest = out / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf8")
    digest = gen.sha256(manifest)
    (out / "manifest.sha256").write_text(digest + "  manifest.jsonl\n")
    meta = {"generator": "research/model-forensics/scripts/generate_tempo_matrix.py", "manifest_sha256": digest, "rows": len(rows),
        "speech": "100% synthetic Piper TTS; controlled digital tempo perturbation, not naturally fast/slow human speech",
        "split_policy": "same script-level bucket policy as robustness corpus; perturbations of a script stay in its split",
        "voice": {"name": "piper:" + gen.VOICE["speaker"], "license": gen.VOICE["license"], "model_sha256": gen.sha256(voice_dir / gen.VOICE["model"]), "config_sha256": gen.sha256(voice_dir / gen.VOICE["config"])},
        "environment": {"platform": platform.platform(), "python": platform.python_version()}}
    (out / "PROVENANCE.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"rows": len(rows), "manifest": str(manifest), "manifest_sha256": digest}, indent=2))


if __name__ == "__main__":
    main()
