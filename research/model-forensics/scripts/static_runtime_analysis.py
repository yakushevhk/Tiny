#!/usr/bin/env python3
"""Static runtime/dependency/SIMD evidence inventory. Audit-only."""
import json
import platform
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/model-forensics/inventory/static-runtime-analysis.json"

KEY_PACKAGES = ["tinyasr", "cpal", "symphonia", "rubato", "serde", "serde_json", "sha2", "libc", "ffmpeg-next"]


def lock_packages(path):
    text = path.read_text()
    out = {}
    for block in text.split("[[package]]")[1:]:
        name = re.search(r'^name = "([^"]+)"', block, re.M)
        ver = re.search(r'^version = "([^"]+)"', block, re.M)
        src = re.search(r'^source = "([^"]+)"', block, re.M)
        chk = re.search(r'^checksum = "([^"]+)"', block, re.M)
        if name and ver:
            out[name.group(1)] = {"version": ver.group(1), "source": src.group(1) if src else None, "checksum": chk.group(1) if chk else None}
    return out


def cpu_flags():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("flags"):
                return sorted(set(line.split(":", 1)[1].split()))
    except Exception:
        pass
    return []


def run(cmd, timeout=60):
    try:
        return subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout).stdout
    except Exception as e:
        return f"unavailable: {e}"


def count_objdump(binary):
    text = run(["objdump", "-d", str(binary)], timeout=120)
    counts = {
        "vpdpbusd": len(re.findall(r"\bvpdpbusd\b", text)),
        "vpmaddubsw": len(re.findall(r"\bvpmaddubsw\b", text)),
        "vfmadd_family": 0,
        "zmm_register_references": len(re.findall(r"\bzmm\d+\b", text)),
        "ymm_register_references": len(re.findall(r"\bymm\d+\b", text)),
    }
    # Python regex does not use POSIX [:alnum:] inside the pattern in the way intended above.
    counts["vfmadd_family"] = len(re.findall(r"\bvfmadd[A-Za-z0-9]*\b", text))
    return counts


def grep_lines(path, needles):
    rows = []
    for no, line in enumerate(path.read_text().splitlines(), 1):
        if any(n in line for n in needles):
            rows.append({"line": no, "text": line.strip()})
    return rows


def main():
    lock = lock_packages(ROOT / "bridge/Cargo.lock")
    flags = cpu_flags()
    kernels = ROOT / "vendor/tinyasr/src/kernels.rs"
    binary = ROOT / "bridge/target/release/tiny-bridge"
    obj = count_objdump(binary) if binary.exists() else {}
    interesting_flags = [x for x in flags if x in {"avx", "avx2", "fma", "avx512f", "avx512bw", "avx512dq", "avx512vl", "avx512_vnni", "avx_vnni", "sse4_2"}]
    data = {
        "generated_by": "research/model-forensics/scripts/static_runtime_analysis.py",
        "host": {"platform": platform.platform(), "machine": platform.machine(), "cpu_simd_flags_present": interesting_flags},
        "bridge_binary": {
            "path": str(binary),
            "exists": binary.exists(),
            "bytes": binary.stat().st_size if binary.exists() else None,
            "sha256": None,
            "objdump_static_instruction_counts": obj,
            "note": "static instruction counts prove runtime-dispatch code is compiled in, not that the host CPU executes that path; perf evidence on this host uses avx2 symbols",
        },
        "dependency_versions": {k: lock.get(k) for k in KEY_PACKAGES if k in lock},
        "tinyasr_kernel_evidence": {
            "x86_runtime_dispatch_lines": grep_lines(kernels, ["target_feature(enable = \"avx\"", "target_feature(enable = \"avx2,fma\"", "target_feature(enable = \"avx512f", "pub enum Path", "X86::Avx512", "X86::Avx2", "TINYASR_KERNEL"]),
            "aarch64_neon_i8mm_lines": grep_lines(kernels, ["i8mm", "dotprod", "Path::Mmla", "Path::Dot"]),
            "integer_layout_comment_lines": [1347, 1348, 1349, 1350, 1351, 1352, 1353, 1354, 1355, 1356, 1357, 1358, 1359, 1360, 1361, 1362, 1363, 1364, 1365],
        },
        "threading_evidence": {
            "tinyasr_lib_lines": "vendor/tinyasr/src/lib.rs:18-20 documents host-selected thread count and same results independent of thread count",
            "par_lines": "vendor/tinyasr/src/par.rs:1-24,32-47,170-209 document deterministic parallel-for, spin-then-sleep worker pool and MIN_WORK cutoff",
            "bridge_default": "bridge/src/main.rs:99-129 defaults threads to 4 and validates 1..32",
        },
    }
    if binary.exists():
        import hashlib
        data["bridge_binary"]["sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    print(json.dumps({"ok": True, "out": str(OUT), "objdump": obj, "host_flags": interesting_flags}, indent=2))


if __name__ == "__main__":
    main()
