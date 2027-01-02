#!/usr/bin/env python3
"""Black-box smoke test for tiny-bridge JSON-lines protocol.

Uses an injected audio file for live mode. That is deliberately not represented as a microphone test.
"""
import argparse, atexit, json, subprocess, sys, threading, time
from pathlib import Path

MODEL_SHA = "78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69"
VAD_SHA = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"
PARA_SHA = "0a1d94dd4580a67ba3a38946ff66681e2640bf02e411604410a12b6103896ac9"

def read_events(proc, events, stderr):
    def err():
        stderr.extend(proc.stderr.readlines())
    threading.Thread(target=err, daemon=True).start()
    for line in proc.stdout:
        try: events.append(json.loads(line))
        except Exception as e: print(f"bad json line {line!r}: {e}", file=sys.stderr)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bridge", default="bridge/target/release/tiny-bridge")
    ap.add_argument("--models", default="models")
    ap.add_argument("--audio", required=True)
    ap.add_argument("--live-seconds", type=float, default=3.0)
    a = ap.parse_args()
    m = Path(a.models)
    proc = subprocess.Popen([a.bridge], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    def cleanup_bridge():
        if proc.poll() is not None: return
        try:
            proc.stdin.write('{"type":"shutdown"}\n'); proc.stdin.flush(); proc.stdin.close()
        except Exception: pass
        try: proc.wait(timeout=2)
        except Exception:
            try: proc.kill(); proc.wait(timeout=2)
            except Exception: pass
    atexit.register(cleanup_bridge)
    events, stderr = [], []
    reader = threading.Thread(target=read_events, args=(proc, events, stderr), daemon=True)
    reader.start()
    def send(x):
        proc.stdin.write(json.dumps(x, separators=(",", ":")) + "\n")
        proc.stdin.flush()
    send({"type":"load","model":str(m/"en-ru-uk.tzf"),"vad":str(m/"silero_vad.onnx"),"para":str(m/"tinypar.tpar"),"model_sha256":MODEL_SHA,"vad_sha256":VAD_SHA,"para_sha256":PARA_SHA,"threads":4})
    deadline=time.time()+10
    while time.time()<deadline and not any(e.get("type")=="loaded" for e in events): time.sleep(.02)
    if not any(e.get("type")=="loaded" for e in events): raise SystemExit("model did not load: "+repr(events+[{"stderr":stderr}]))
    send({"type":"file","request":1,"path":a.audio,"lang":"ru","beam":4})
    deadline=time.time()+30
    while time.time()<deadline and not any(e.get("type")=="done" and e.get("request")==1 for e in events): time.sleep(.02)
    file_done=[e for e in events if e.get("type")=="done" and e.get("request")==1]
    file_commits=[e for e in events if e.get("type")=="commit" and e.get("request")==1]
    if not file_done or not file_commits: raise SystemExit("file smoke failed: "+repr(events[-10:]))
    send({"type":"live_start","request":2,"device":"inject:"+a.audio,"lang":"ru","beam":4})
    time.sleep(a.live_seconds)
    send({"type":"live_stop","request":2})
    deadline=time.time()+30
    while time.time()<deadline and not any(e.get("type")=="done" and e.get("request")==2 for e in events): time.sleep(.02)
    live_done=[e for e in events if e.get("type")=="done" and e.get("request")==2]
    live_started=[e for e in events if e.get("type")=="started" and e.get("request")==2]
    if not live_done: raise SystemExit("live injected smoke did not finish: "+repr(events[-20:]))
    if not live_started or not live_started[0].get("simulated_input"): raise SystemExit("live injected input was not labelled simulated_input")
    send({"type":"shutdown"})
    proc.stdin.close()
    proc.wait(timeout=5)
    print(json.dumps({
        "file":{"commits":len(file_commits),"audio":file_done[0]["audio"],"elapsed":file_done[0]["elapsed"],"rtf":file_done[0]["realtime_factor"]},
        "live_injected":{"audio":live_done[0]["audio"],"elapsed":live_done[0]["elapsed"],"simulated_input":True},
        "stderr":"".join(stderr),
    }, indent=2))
if __name__ == "__main__": main()
