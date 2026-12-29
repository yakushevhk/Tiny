#!/usr/bin/env python3
"""Download the fixed upstream Tiny runtime assets and verify both compressed and uncompressed SHA256.

The app never downloads models silently. Run this script explicitly or download release assets yourself.
"""
import argparse, gzip, hashlib, json, shutil, sys, tempfile, urllib.request
from pathlib import Path

BASE = "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models"
ASSETS = {
    "en-ru-uk.tzf": {
        "gz": "en-ru-uk.tzf.gz",
        "gz_sha256": "5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53",
        "sha256": "78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69",
        "license": "Apache-2.0 (TelegramMessenger/TinyASR)",
    },
    "silero_vad.onnx": {
        "gz": "silero_vad.onnx.gz",
        "gz_sha256": "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13",
        "sha256": "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31",
        "license": "MIT (Silero VAD), distributed in TinyASR",
    },
    "tinypar.tpar": {
        "gz": "tinypar.tpar.gz",
        "gz_sha256": "cc84c450dd4e4fd84932e09f1e4154cced22ce2026a2e949d26ceeca072a4d50",
        "sha256": "0a1d94dd4580a67ba3a38946ff66681e2640bf02e411604410a12b6103896ac9",
        "license": "Apache-2.0 (TelegramMessenger/TinyASR)",
    },
}

def sha256_path(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def download(url, dst):
    req = urllib.request.Request(url, headers={"User-Agent": "tiny-model-fetch/0.1"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
        shutil.copyfileobj(r, f, 1024 * 1024)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="models", help="output cache directory")
    ap.add_argument("--check", action="store_true", help="only verify existing files")
    a = ap.parse_args()
    out = Path(a.dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"upstream": BASE, "files": ASSETS}
    ok = True
    for name, meta in ASSETS.items():
        dst = out / name
        if not dst.exists():
            if a.check:
                print(f"missing {dst}", file=sys.stderr)
                ok = False
                continue
            with tempfile.TemporaryDirectory(dir=out) as td:
                gz = Path(td) / meta["gz"]
                print(f"download {meta['gz']}")
                download(f"{BASE}/{meta['gz']}", gz)
                got_gz = sha256_path(gz)
                if got_gz != meta["gz_sha256"]:
                    raise SystemExit(f"compressed sha256 mismatch for {meta['gz']}: {got_gz}")
                tmp = Path(td) / name
                with gzip.open(gz, "rb") as r, open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f, 1024 * 1024)
                got = sha256_path(tmp)
                if got != meta["sha256"]:
                    raise SystemExit(f"sha256 mismatch for {name}: {got}")
                tmp.replace(dst)
        got = sha256_path(dst)
        if got != meta["sha256"]:
            print(f"bad {dst}: {got}", file=sys.stderr)
            ok = False
        else:
            print(f"ok {dst} sha256={got}")
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return 0 if ok else 1

if __name__ == "__main__":
    raise SystemExit(main())
