#!/usr/bin/env python3
"""Aggregate the demangled flat perf report into audit hotspot buckets."""
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
IN = ROOT / "research/model-forensics/results/tiny-bridge-perf-report-demangled.txt"
OUT = ROOT / "research/model-forensics/results/perf-hotspots.json"

RULES = [
    ("integer GEMM/dequant kernels", ["int_raw", "rows_avx", "act_avx", "q8p_avx", "QuantF>::gemm", "QuantF as tinyasr::kernels::Panels", "Quant>::gemm_x86", "Tensors>::linear_named"]),
    ("thread pool synchronization/spin/wait", ["__rust_begin_short_backtrace", "Pool>::run::Finish", "libc.so.6", "syscall", "[vdso]", "[unknown]"]),
    ("encoder/frontend nonlinearities and convolution taps", ["swoosh", "advance_batch", "Embed>::convnext", "Conv>::add_to", "softmax_inplace", "AttnWeights"]),
    ("decoder/joiner/TDT search", ["Model>::search", "beam_tdt", "Lstm>::step", "dec_conv_g4", "log_sum_exp"]),
    ("feature extraction/VAD", ["fbank::Fbank", "tinyasr::vad"]),
    ("tinypar paragraphing", ["tinypar"]),
    ("checksum/model load", ["sha256"]),
    ("memory allocation", ["malloc", "calloc"]),
]
ROW = re.compile(r"^\s*([0-9.]+)%\s+(\S+)\s+(\S+)\s+\[.\]\s+(.*)$")


def bucket(sym, shared):
    text = sym + " " + shared
    for name, needles in RULES:
        if any(n in text for n in needles):
            return name
    return "other/unattributed"


def main():
    rows = []
    groups = defaultdict(float)
    counts = defaultdict(int)
    for line in IN.read_text().splitlines():
        m = ROW.match(line)
        if not m:
            continue
        pct = float(m.group(1))
        command, shared, sym = m.group(2), m.group(3), m.group(4).strip()
        b = bucket(sym, shared)
        rows.append({"percent": pct, "command": command, "shared_object": shared, "symbol": sym, "bucket": b})
        groups[b] += pct
        counts[b] += 1
    out = {
        "generated_by": "research/model-forensics/scripts/analyze_perf_report.py",
        "input": str(IN),
        "method_note": "flat perf report percentages are disjoint leaf-symbol samples; buckets group symbols heuristically and total less than 100 because rows below perf --percent-limit 0.2 and unparsable lines are omitted",
        "buckets": [
            {"bucket": k, "percent_sum": round(v, 2), "rows": counts[k]}
            for k, v in sorted(groups.items(), key=lambda x: x[1], reverse=True)
        ],
        "rows": rows,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps({"ok": True, "out": str(OUT), "buckets": out["buckets"][:8]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
