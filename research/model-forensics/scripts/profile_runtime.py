#!/usr/bin/env python3
"""Coarse runtime/load/memory profiler for the pinned bridge+model stack.

This is audit-only. It does not alter weights or application code. The optional
perf mode temporarily lowers kernel.perf_event_paranoid with sudo and restores it.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUTDIR = ROOT / "research/model-forensics/results"
OUTDIR.mkdir(parents=True, exist_ok=True)

MODEL_SHA = "78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69"
VAD_SHA = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"
PARA_SHA = "0a1d94dd4580a67ba3a38946ff66681e2640bf02e411604410a12b6103896ac9"


def read_events(proc, events, errors):
    threading.Thread(target=lambda: errors.extend(proc.stderr.readlines()), daemon=True).start()
    for line in proc.stdout:
        try:
            events.append(json.loads(line))
        except Exception:
            pass


def proc_stats(pid):
    try:
        st = Path(f"/proc/{pid}/status").read_text()
        def val(k):
            m = re.search(rf"^{k}:\s*(\d+)", st, re.M)
            return int(m.group(1)) if m else 0
        stat = Path(f"/proc/{pid}/stat").read_text().split()
        return {
            "rss_kib": val("VmRSS"),
            "threads": val("Threads"),
            "utime_ticks": int(stat[13]),
            "stime_ticks": int(stat[14]),
        }
    except Exception:
        return {"rss_kib": 0, "threads": 0, "utime_ticks": 0, "stime_ticks": 0}


def sample_proc(pid, samples, stop, interval=0.01):
    def loop():
        while not stop[0]:
            samples.append((time.time(), proc_stats(pid)))
            time.sleep(interval)
    t = threading.Thread(target=loop, daemon=True)
    t.start()
    return t


def evict_pages(paths):
    if not hasattr(os, "posix_fadvise"):
        return False
    ok = True
    for p in paths:
        try:
            fd = os.open(p, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except Exception:
            ok = False
    subprocess.run(["sync"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return ok


def spawn_bridge(bridge, perf_out=None):
    cmd = [str(bridge)]
    if perf_out:
        cmd = ["perf", "record", "-q", "-o", str(perf_out), "--", str(bridge)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    events, errors = [], []
    threading.Thread(target=read_events, args=(proc, events, errors), daemon=True).start()
    return proc, events, errors


def send(proc, x):
    proc.stdin.write(json.dumps(x, separators=(",", ":")) + "\n")
    proc.stdin.flush()


def shutdown(proc):
    if proc.poll() is not None:
        return
    try:
        proc.stdin.write('{"type":"shutdown"}\n')
        proc.stdin.flush()
        proc.stdin.close()
    except Exception:
        pass
    try:
        proc.wait(timeout=4)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=3)
        except Exception:
            pass


def measure_load(bridge, models, evict=False):
    paths = [models / "en-ru-uk.tzf", models / "silero_vad.onnx", models / "tinypar.tpar"]
    evicted = evict_pages(paths) if evict else False
    proc, events, errors = spawn_bridge(bridge)
    samples, stop = [], [False]
    sample_proc(proc.pid, samples, stop, 0.005)
    t_spawn = time.time()
    time.sleep(0.005)
    t_req = time.time()
    send(proc, {"type": "load", "model": str(models / "en-ru-uk.tzf"), "vad": str(models / "silero_vad.onnx"), "para": str(models / "tinypar.tpar"), "model_sha256": MODEL_SHA, "vad_sha256": VAD_SHA, "para_sha256": PARA_SHA, "threads": 4})
    deadline = time.time() + 20
    while time.time() < deadline and not any(e.get("type") == "loaded" for e in events):
        time.sleep(0.005)
    t_loaded = time.time()
    ok = any(e.get("type") == "loaded" for e in events)
    after = proc_stats(proc.pid)
    stop[0] = True
    shutdown(proc)
    peak = max((x[1]["rss_kib"] for x in samples), default=after["rss_kib"])
    return {
        "ok": ok,
        "evict_requested": evict,
        "evict_posix_fadvise_ok": evicted,
        "spawn_to_loaded_wall_s": t_loaded - t_spawn if ok else None,
        "load_request_to_loaded_wall_s": t_loaded - t_req if ok else None,
        "rss_after_loaded_kib": after["rss_kib"],
        "peak_rss_during_load_kib": peak,
        "threads_after_loaded": after["threads"],
        "stderr": "".join(errors)[-1000:],
    }


def wait_done(events, request, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if any(e.get("type") == "done" and e.get("request") == request for e in events):
            return True
        time.sleep(0.02)
    return False


def measure_file_inference(bridge, models, audio, beam=4, perf_out=None):
    proc, events, errors = spawn_bridge(bridge, perf_out=perf_out)
    send(proc, {"type": "load", "model": str(models / "en-ru-uk.tzf"), "vad": str(models / "silero_vad.onnx"), "para": str(models / "tinypar.tpar"), "model_sha256": MODEL_SHA, "vad_sha256": VAD_SHA, "para_sha256": PARA_SHA, "threads": 4})
    deadline = time.time() + 20
    while time.time() < deadline and not any(e.get("type") == "loaded" for e in events):
        time.sleep(0.01)
    if not any(e.get("type") == "loaded" for e in events):
        shutdown(proc)
        raise RuntimeError("model did not load for inference profile")
    samples, stop = [], [False]
    sample_proc(proc.pid, samples, stop, 0.02)
    before = proc_stats(proc.pid)
    t0 = time.time()
    send(proc, {"type": "file", "request": 91, "path": str(audio), "lang": "ru", "beam": beam})
    ok = wait_done(events, 91, max(60, 180))
    wall = time.time() - t0
    after = proc_stats(proc.pid)
    stop[0] = True
    done = [e for e in events if e.get("type") == "done" and e.get("request") == 91]
    peak = max((x[1]["rss_kib"] for x in samples), default=after["rss_kib"])
    maxthreads = max((x[1]["threads"] for x in samples), default=after["threads"])
    hz = os.sysconf(os.sysconf_names.get("SC_CLK_TCK", "SC_CLK_TCK"))
    cpu_ticks = (after["utime_ticks"] + after["stime_ticks"]) - (before["utime_ticks"] + before["stime_ticks"])
    shutdown(proc)
    return {
        "ok": ok,
        "audio": str(audio),
        "beam": beam,
        "wall_s": wall,
        "done_event": done[-1] if done else None,
        "audio_seconds": done[-1].get("audio") if done else None,
        "process_cpu_s_estimate": cpu_ticks / hz,
        "process_cpu_percent_of_one_core_estimate": (cpu_ticks / hz / wall * 100) if wall else None,
        "peak_rss_kib": peak,
        "max_threads": maxthreads,
        "stderr_tail": "".join(errors)[-1000:],
    }


def percentile(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    f = k - lo
    return xs[lo] * (1 - f) + xs[hi] * f


def summarize(rows, key):
    vals = [x[key] for x in rows if x.get(key) is not None]
    return {"n": len(vals), "mean": statistics.mean(vals) if vals else None, "p50": percentile(vals, 50), "p95": percentile(vals, 95), "min": min(vals) if vals else None, "max": max(vals) if vals else None}


def set_paranoid(value):
    subprocess.run(["sudo", "sysctl", "-w", f"kernel.perf_event_paranoid={value}"], check=True, stdout=subprocess.DEVNULL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bridge", default=str(ROOT / "bridge/target/release/tiny-bridge"))
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--audio", default=str(ROOT / "fixtures/piper-ru-paragraphs.flac"))
    ap.add_argument("--perf-audio", default="")
    ap.add_argument("--perf", action="store_true")
    a = ap.parse_args()
    bridge = Path(a.bridge)
    models = Path(a.models)
    cold = [measure_load(bridge, models, evict=True) for _ in range(3)]
    warm = [measure_load(bridge, models, evict=False) for _ in range(5)]
    inference = measure_file_inference(bridge, models, Path(a.audio), beam=4)
    out = {
        "generated_by": "research/model-forensics/scripts/profile_runtime.py",
        "bridge": str(bridge),
        "models": str(models),
        "static_model_file_bytes": (models / "en-ru-uk.tzf").stat().st_size,
        "static_aux_file_bytes": (models / "silero_vad.onnx").stat().st_size + (models / "tinypar.tpar").stat().st_size,
        "cold_cache_note": "cold rows use POSIX_FADV_DONTNEED on the three model files before spawn; this is a best-effort page-cache eviction, not a hardware cold boot",
        "cold_loads": cold,
        "warm_loads": warm,
        "cold_load_summary": summarize(cold, "load_request_to_loaded_wall_s"),
        "warm_load_summary": summarize(warm, "load_request_to_loaded_wall_s"),
        "warm_rss_after_load_summary": summarize(warm, "rss_after_loaded_kib"),
        "file_inference_fixture": inference,
    }
    if a.perf:
        perf_audio = Path(a.perf_audio or a.audio)
        perf_data = OUTDIR / "tiny-bridge-perf.data"
        perf_txt = OUTDIR / "tiny-bridge-perf-report.txt"
        old = Path("/proc/sys/kernel/perf_event_paranoid").read_text().strip()
        try:
            set_paranoid("1")
            prof = measure_file_inference(bridge, models, perf_audio, beam=4, perf_out=perf_data)
        finally:
            set_paranoid(old)
        rep = subprocess.run(["perf", "report", "--stdio", "--percent-limit", "0.2", "-i", str(perf_data)], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
        perf_txt.write_text(rep.stdout)
        # In perf mode spawn_bridge's pid is the perf wrapper, not the tiny-bridge
        # child. Keep timing/event evidence, but do not publish meaningless RSS/CPU
        # measurements collected from that wrapper.
        for k in ("process_cpu_s_estimate", "process_cpu_percent_of_one_core_estimate", "peak_rss_kib", "max_threads"):
            prof[k] = None
        prof["resource_note"] = "RSS/CPU/thread fields are null here because the sampled pid was perf(1); use file_inference_fixture for non-perf coarse resource evidence"
        out["perf_file_inference"] = prof
        out["perf_report_path"] = str(perf_txt)
        out["perf_note"] = "perf record temporarily set kernel.perf_event_paranoid=1 and restored the prior value; symbols are userspace Rust symbols because the release binary is not stripped"
    path = OUTDIR / "runtime-profile.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps({"ok": True, "out": str(path), "cold": out["cold_load_summary"], "warm": out["warm_load_summary"], "inference_wall": inference["wall_s"], "perf": bool(a.perf)}, indent=2))


if __name__ == "__main__":
    main()
