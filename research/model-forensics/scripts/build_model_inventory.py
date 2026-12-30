#!/usr/bin/env python3
"""Build machine-readable forensic inventories for the pinned TinyASR artifacts.

Audit-only: reads model files and public metadata; never modifies model weights.
"""
import csv
import gzip
import hashlib
import json
import os
import platform
import re
import struct
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REV = ROOT / "research/tinyasr-reverse"
OUT = ROOT / "research/model-forensics/inventory"
sys.path.insert(0, str(REV / "scripts"))
from tzf import Tzf  # noqa: E402

MODELS = ROOT / "models"
EXPECTED = {
    "en-ru-uk.tzf": {
        "sha256": "78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69",
        "gz_sha256": "5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53",
        "source": "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/en-ru-uk.tzf.gz",
        "license": "Apache-2.0",
    },
    "silero_vad.onnx": {
        "sha256": "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31",
        "gz_sha256": "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13",
        "source": "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/silero_vad.onnx.gz",
        "license": "Apache-2.0 redistribution in TinyASR; upstream Silero VAD is MIT",
    },
    "tinypar.tpar": {
        "sha256": "0a1d94dd4580a67ba3a38946ff66681e2640bf02e411604410a12b6103896ac9",
        "gz_sha256": "cc84c450dd4e4fd84932e09f1e4154cced22ce2026a2e949d26ceeca072a4d50",
        "source": "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/tinypar.tpar.gz",
        "license": "Apache-2.0 redistribution in TinyASR",
    },
}


def sha256_path(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def gzip_sha256(path):
    raw = open(path, "rb").read()
    return hashlib.sha256(gzip.compress(raw, compresslevel=9, mtime=0)).hexdigest()


def module_of(name):
    m = re.match(r"encoder\.encoders\.(\d+)\.", name)
    if m:
        return f"encoder_stack_{m.group(1)}"
    for prefix in ("encoder_embed", "decoder", "joiner", "eou_head", "lang_embed"):
        if name.startswith(prefix + ".") or name == prefix:
            return prefix
    if name.startswith("encoder."):
        return "encoder_other"
    return "other"


def submodule_of(name):
    if ".self_attn_weights" in name:
        return "self_attn_weights"
    if ".self_attn1" in name or ".self_attn2" in name:
        return "self_attention"
    if ".nonlin_attention" in name:
        return "nonlin_attention"
    if ".feed_forward" in name:
        return "feed_forward"
    if ".conv_module" in name:
        return "conv_module"
    if ".norm" in name or name.endswith(".log_scale"):
        return "norm"
    if "bypass" in name:
        return "bypass"
    if "depthwise_conv" in name:
        return "depthwise_conv"
    if "embedding" in name:
        return "embedding"
    if "lstm" in name:
        return "lstm"
    if "duration" in name:
        return "duration_head"
    if "output_linear" in name:
        return "output_projection"
    if "encoder_proj" in name or "decoder_proj" in name:
        return "joiner_projection"
    return "other"


def piece_flags(piece):
    chars = [c for c in piece if c not in "<>:" and c != "▁"]
    return {
        "has_cyrillic": any("CYRILLIC" in unicodedata.name(c, "") for c in piece),
        "has_latin": any(("LATIN" in unicodedata.name(c, "")) for c in piece),
        "has_digit": any(c.isdigit() for c in piece),
        "has_yo": any(c in "ёЁ" for c in piece),
        "has_uppercase": any(c.isupper() for c in piece),
        "has_punctuation": any(unicodedata.category(c).startswith("P") for c in piece),
        "has_symbol": any(unicodedata.category(c).startswith("S") for c in piece),
        "has_combining": any(unicodedata.combining(c) for c in piece),
        "is_duplicate_alias": piece.startswith("<dup:"),
        "is_reserved": piece.startswith("<reserved"),
        "is_control_or_special": piece.startswith("<") and piece.endswith(">") and not piece.startswith("<dup:"),
        "unicode_categories": sorted({unicodedata.category(c) for c in chars}),
    }


def lang_block(i, shared, size):
    if i < shared:
        return "shared"
    k = (i - shared) // size
    return {0: "en", 1: "ru", 2: "uk"}.get(k, f"block{k}")


def load_tpar_header_robust(path):
    b = open(path, "rb").read()
    if len(b) < 12 or b[:8] != b"TPAR4\0\0\0":
        raise ValueError("not a TPAR4 file")
    header_len = struct.unpack("<I", b[8:12])[0]
    start = 12
    end = start + header_len
    if end > len(b):
        raise ValueError("truncated TPAR header")
    hdr = json.loads(b[start:end].decode("utf-8"))
    if hdr.get("magic") != "TPAR4":
        raise ValueError("TPAR header magic mismatch")
    return hdr, start, end


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    artifacts = []
    for name, meta in EXPECTED.items():
        p = MODELS / name
        actual = sha256_path(p)
        artifacts.append({
            "name": name,
            "path": str(p),
            "bytes": p.stat().st_size,
            "sha256": actual,
            "expected_sha256": meta["sha256"],
            "sha256_match": actual == meta["sha256"],
            "upstream_compressed_sha256": meta["gz_sha256"],
            "source": meta["source"],
            "license": meta["license"],
        })
    artifact_manifest = {
        "generated_by": "research/model-forensics/scripts/build_model_inventory.py",
        "audit_only": True,
        "host": {"platform": platform.platform(), "python": platform.python_version()},
        "artifacts": artifacts,
        "upstream": {
            "repository": "https://github.com/dkaraush/tinyasr",
            "base_commit": "c2e03f26442ab2e4b9e14c3919a85eede2f86d84",
            "model_repo": "https://huggingface.co/TelegramMessenger/TinyASR",
            "checkpoint_manifest_entry": {
                "model": "en-ru-uk.tzf.gz",
                "architecture": "zipformer",
                "weight_origin": "original",
                "checkpoint": "checkpoints/float32/en-ru-uk/model.safetensors",
                "checkpoint_bytes": 264887600,
                "checkpoint_sha256": "e5c47d158af0c31fe0dde7471876b967f6b0cadb99964caa9e2e3108dc72f461",
                "runtime_compressed_sha256": "5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53",
                "layout": "training",
            },
        },
    }
    (OUT / "artifact-manifest.json").write_text(json.dumps(artifact_manifest, ensure_ascii=False, indent=2))

    z = Tzf(str(MODELS / "en-ru-uk.tzf"))
    tensors = []
    for order, name in enumerate(z.tensor_order):
        x = z.tensors[name]
        d = x.as_dict()
        d.update({
            "order": order,
            "module": module_of(name),
            "submodule": submodule_of(name),
            "float32_equivalent_bytes": x.values * 4,
            "storage_ratio_vs_f32": x.stored_bytes / (x.values * 4) if x.values else 0,
        })
        tensors.append(d)
    with open(OUT / "tzf-tensors.csv", "w", newline="") as f:
        cols = ["order", "name", "module", "submodule", "kind", "dims", "values", "group", "scale_type", "stored_bytes", "float32_equivalent_bytes", "storage_ratio_vs_f32", "raw_offset", "raw_bytes", "scale_offset", "scale_bytes"]
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(tensors)

    totals = defaultdict(lambda: {"tensors": 0, "values": 0, "stored_bytes": 0, "float32_equivalent_bytes": 0, "int4_values": 0, "int8_values": 0, "f32_values": 0})
    for t in tensors:
        for key in (t["module"], f'{t["module"]}/{t["submodule"]}', "ALL"):
            g = totals[key]
            g["tensors"] += 1
            g["values"] += t["values"]
            g["stored_bytes"] += t["stored_bytes"]
            g["float32_equivalent_bytes"] += t["float32_equivalent_bytes"]
            if t["kind"] == "int4":
                g["int4_values"] += t["values"]
            elif t["kind"] == "int8":
                g["int8_values"] += t["values"]
            else:
                g["f32_values"] += t["values"]
    rows = []
    for k, v in sorted(totals.items()):
        row = {"group": k, **v}
        row["storage_ratio_vs_f32"] = v["stored_bytes"] / v["float32_equivalent_bytes"] if v["float32_equivalent_bytes"] else 0
        rows.append(row)
    with open(OUT / "tzf-module-summary.csv", "w", newline="") as f:
        cols = ["group", "tensors", "values", "stored_bytes", "float32_equivalent_bytes", "storage_ratio_vs_f32", "int4_values", "int8_values", "f32_values"]
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)

    shared, size = z.cfg["shared"], z.cfg["lang_size"]
    pieces = []
    for i, p in enumerate(z.pieces):
        row = {"id": i, "piece": p, "block": lang_block(i, shared, size), "chars": len(p), "utf8_bytes": len(p.encode())}
        row.update(piece_flags(p))
        pieces.append(row)
    with open(OUT / "tzf-pieces.csv", "w", newline="") as f:
        cols = list(pieces[0].keys())
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(pieces)

    def block_rows(block):
        return [p for p in pieces if p["block"] == block]
    token_stats = {}
    for block in ("shared", "en", "ru", "uk"):
        rs = block_rows(block)
        token_stats[block] = {
            "pieces": len(rs),
            "cyrillic": sum(x["has_cyrillic"] for x in rs),
            "latin": sum(x["has_latin"] for x in rs),
            "digit": sum(x["has_digit"] for x in rs),
            "yo": sum(x["has_yo"] for x in rs),
            "uppercase": sum(x["has_uppercase"] for x in rs),
            "punctuation": sum(x["has_punctuation"] for x in rs),
            "symbol": sum(x["has_symbol"] for x in rs),
            "combining": sum(x["has_combining"] for x in rs),
            "duplicate_alias": sum(x["is_duplicate_alias"] for x in rs),
        }
    ru = block_rows("ru")
    missing_terms = {}
    for term in ["миллион", "миллиард", "рубл", "процент", "двадцать", "четыреста", "тысяч", "ё", "ChatGPT", "Telegram", "WiFi", "Wi-Fi"]:
        missing_terms[term] = [x["id"] for x in ru if term.lower() in x["piece"].lower()]
    tzf_manifest = {
        "path": str(MODELS / "en-ru-uk.tzf"),
        "magic": z.magic,
        "file_size": z.file_size,
        "end_offset": z.end_offset,
        "trailing_bytes": z.file_size - z.end_offset,
        "cfg": z.cfg,
        "text_cfg": z.text,
        "tensor_count": len(z.tensor_order),
        "piece_count": len(z.pieces),
        "language_ranges": {
            "shared": [0, shared - 1],
            "en": [shared, shared + size - 1],
            "ru": [shared + size, shared + 2 * size - 1],
            "uk": [shared + 2 * size, shared + 3 * size - 1],
        },
        "totals": totals["ALL"],
        "module_totals": {k: v for k, v in sorted(totals.items()) if "/" not in k},
        "tokenizer_stats": token_stats,
        "selected_ru_term_piece_matches": missing_terms,
    }
    (OUT / "tzf-manifest.json").write_text(json.dumps(tzf_manifest, ensure_ascii=False, indent=2))

    # Tinypar header is a self-describing JSON document followed by packed tensors.
    hdr, json_start, payload_start = load_tpar_header_robust(MODELS / "tinypar.tpar")
    tinypar_inventory = {
        "path": str(MODELS / "tinypar.tpar"),
        "json_header_offset": json_start,
        "payload_offset_including_json_end": payload_start,
        "header": hdr,
        "tensor_count": len(hdr.get("tensors", [])),
        "parameter_values": sum(int(__import__("math").prod(t["shape"])) for t in hdr.get("tensors", [])),
        "q4_tensors": sum(t.get("dtype") == "q4g64" for t in hdr.get("tensors", [])),
        "f16_tensors": sum(t.get("dtype") == "f16" for t in hdr.get("tensors", [])),
    }
    (OUT / "tinypar-inventory.json").write_text(json.dumps(tinypar_inventory, ensure_ascii=False, indent=2))

    runtime_versions = {
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "logical_cpus": os.cpu_count(),
        },
        "tools": {},
    }
    import subprocess
    for key, cmd in {
        "rustc": ["rustc", "--version"],
        "cargo": ["cargo", "--version"],
        "blood": [str(Path.home() / ".local/blood/blood"), "--version"],
        "ffmpeg": ["ffmpeg", "-version"],
    }.items():
        try:
            out = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=5).stdout.splitlines()
            runtime_versions["tools"][key] = out[0] if out else "no output"
        except Exception as e:
            runtime_versions["tools"][key] = f"unavailable: {e}"
    (OUT / "runtime-versions.json").write_text(json.dumps(runtime_versions, ensure_ascii=False, indent=2))
    print(json.dumps({"ok": True, "out": str(OUT), "tzf_tensors": len(tensors), "pieces": len(pieces)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
