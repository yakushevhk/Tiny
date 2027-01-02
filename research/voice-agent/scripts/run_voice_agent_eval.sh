#!/usr/bin/env bash
# Reproducible local voice-to-agent/realtime evaluation. Synthetic/injected input
# only; realtime-paced files are not microphone evidence. Requires X11 for UI smoke.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
OUT="${OUT:-research/voice-agent/results}"
ROBUST_MANIFEST="${ROBUST_MANIFEST:-/tmp/tiny-robustness-corpus/manifest.jsonl}"
BRIDGE="${BRIDGE:-bridge/target/release/tiny-bridge}"
BASELINE_BRIDGE="${BASELINE_BRIDGE:-/tmp/tiny-bridge-baseline-5e0de74}"
LATENCY_MANIFEST="${LATENCY_MANIFEST:-/tmp/tiny-voice-latency110-manifest.jsonl}"
TRIMMED_MANIFEST="${TRIMMED_MANIFEST:-/tmp/tiny-voice-latency110-trimmed-manifest.jsonl}"
CAND_ONSET_MS="${CAND_ONSET_MS:-80}"
CAND_REFRESH_MS="${CAND_REFRESH_MS:-80}"
CAND_BACKOFF_MS="${CAND_BACKOFF_MS:-640}"
CAND_WARMUP_MS="${CAND_WARMUP_MS:-800}"
CAND_FINAL_BEAM="${CAND_FINAL_BEAM:-3}"
mkdir -p "$OUT"

python3 scripts/generate_nonspeech_controls.py --out /tmp/tiny-nonspeech-100 > "$OUT/nonspeech-provenance.json"
python3 research/voice-agent/scripts/build_latency_manifest.py "$ROBUST_MANIFEST" \
  --out "$LATENCY_MANIFEST" > "$OUT/latency-manifest-provenance.json"
python3 research/voice-agent/scripts/build_trimmed_latency_manifest.py "$LATENCY_MANIFEST" \
  --out "$TRIMMED_MANIFEST" > "$OUT/trimmed-latency-manifest-provenance.json"

# Paired n=110 realtime-paced trimmed voice-command fixtures. Baseline is the
# verified 5e0de74 bridge binary; candidate is the current opt-in low-CPU fast mode.
# Both use four threads. Monitoring includes the benchmark driver plus bridge child.
python3 research/voice-agent/scripts/run_live_benchmark_monitored.py "$TRIMMED_MANIFEST" \
  --bridge "$BASELINE_BRIDGE" --out "$OUT/final-live-baseline" \
  --resources "$OUT/final-live-baseline-resources.json" --rows-per-lang 200 \
  > "$OUT/final-live-baseline-run.json"
python3 research/voice-agent/scripts/run_live_benchmark_monitored.py "$TRIMMED_MANIFEST" \
  --bridge "$BRIDGE" --out "$OUT/final-live-candidate" \
  --resources "$OUT/final-live-candidate-resources.json" --rows-per-lang 200 \
  --redecode-onset-ms "$CAND_ONSET_MS" --redecode-refresh-ms "$CAND_REFRESH_MS" --redecode-backoff-ms "$CAND_BACKOFF_MS" --redecode-warmup-ms "$CAND_WARMUP_MS" --final-beam "$CAND_FINAL_BEAM" \
  > "$OUT/final-live-candidate-run.json"
python3 research/runtime-opt/scripts/compare_live_benchmarks.py \
  "$OUT/final-live-baseline/results.jsonl" "$OUT/final-live-candidate/results.jsonl" \
  > "$OUT/final-live-paired.json"
python3 research/voice-agent/scripts/score_live_quality.py "$TRIMMED_MANIFEST" \
  "$OUT/final-live-baseline/results.jsonl" --out "$OUT/final-live-baseline-quality.json" \
  > "$OUT/final-live-baseline-quality-print.json"
python3 research/voice-agent/scripts/score_live_quality.py "$TRIMMED_MANIFEST" \
  "$OUT/final-live-candidate/results.jsonl" --out "$OUT/final-live-candidate-quality.json" \
  > "$OUT/final-live-candidate-quality-print.json"
python3 research/voice-agent/scripts/compare_live_quality.py "$TRIMMED_MANIFEST" \
  "$OUT/final-live-baseline/results.jsonl" "$OUT/final-live-candidate/results.jsonl" \
  > "$OUT/final-live-quality-paired.json"
python3 research/voice-agent/scripts/analyze_final_voice.py "$OUT" \
  > "$OUT/final-voice-gates-print.json"

# File-mode quality over the full synthetic dev robustness corpus.
python3 scripts/benchmark_file.py "$ROBUST_MANIFEST" --split dev --out "$OUT/file-dev"

# Realtime-paced negative controls: 100 deterministic silence/noise rows.
python3 scripts/benchmark_live_injected.py /tmp/tiny-nonspeech-100/manifest.jsonl \
  --bridge "$BRIDGE" --out "$OUT/nonspeech-live" --split all --per-lang 100 \
  --realtime --threads 4 --low-cpu --redecode-onset-ms "$CAND_ONSET_MS" \
  --redecode-refresh-ms "$CAND_REFRESH_MS" --redecode-backoff-ms "$CAND_BACKOFF_MS" \
  --redecode-warmup-ms "$CAND_WARMUP_MS" --final-beam "$CAND_FINAL_BEAM"

# File-mode negative controls, including dictionary-enabled worst case.
python3 scripts/benchmark_file.py /tmp/tiny-nonspeech-100/manifest.jsonl \
  --split all --out "$OUT/nonspeech-file-plain"
python3 scripts/benchmark_file.py /tmp/tiny-nonspeech-100/manifest.jsonl \
  --split all --out "$OUT/nonspeech-file-dict" \
  --hotwords 'Ася Морозова,Nokia,WiFi,FIC West,Amber Vale,ticket,deploy' \
  --context-score 3.0

# Local freely available streaming reference on the same machine/fixtures. This is
# vosk-model-small-ru-0.22 only: lowercase/no punctuation and much lower quality on
# this corpus, so it is an availability-labeled reference rather than a speed crown.
if [[ -d /tmp/vosk-models/vosk-model-small-ru-0.22 ]]; then
  python3 research/voice-agent/scripts/vosk_streaming_reference.py "$TRIMMED_MANIFEST" \
    --out "$OUT/vosk-streaming-reference.jsonl" --split dev --limit 20 \
    > "$OUT/vosk-streaming-reference-print.json"
fi

# Bridge protocol/negative-path stress including configurable VAD auto-stop validation.
python3 scripts/bridge_stress.py --speech fixtures/piper-ru-digits.opus --work /tmp/tiny-stress-voice-agent > "$OUT/bridge-stress.json"

# Native Blood UI end-to-end explicit-send smoke and startup/idle resources.
if [[ -n "${DISPLAY:-}" ]]; then
  python3 scripts/voice_agent_e2e.py --out "$OUT/e2e"
  python3 scripts/measure_startup_idle.py --out "$OUT/startup-idle.json"
else
  echo '{"blocked":"DISPLAY unavailable; native X11 UI smoke not run"}' > "$OUT/ui-blocked.json"
fi

# Optional extended realtime research sweeps. These take many wall-clock minutes because
# input is paced at realtime; they are separated from the core gate.
if [[ "${RUN_EXTENDED:-0}" == 1 ]]; then
  OUT=/tmp/tiny-chunk-sweep bash research/voice-agent/scripts/run_chunk_sweep.sh
  OUT=/tmp/tiny-warmup-screen bash research/voice-agent/scripts/run_warmup_screen.sh
  OUT=/tmp/tiny-stable-display-screen bash research/voice-agent/scripts/run_stable_display_screen.sh
  python3 research/voice-agent/scripts/run_live_benchmark_monitored.py /tmp/tiny-wordtimed-corpus/manifest.jsonl \
    --bridge "$BRIDGE" --out "$OUT/wordtimed" --resources "$OUT/wordtimed-resources.json" \
    --rows-per-lang 100 --split all --redecode-onset-ms "$CAND_ONSET_MS" \
    --redecode-refresh-ms "$CAND_REFRESH_MS" --redecode-backoff-ms "$CAND_BACKOFF_MS" \
    --redecode-warmup-ms "$CAND_WARMUP_MS" --final-beam "$CAND_FINAL_BEAM"
  python3 research/voice-agent/scripts/analyze_word_timed_latency.py \
    /tmp/tiny-wordtimed-corpus/manifest.jsonl "$OUT/wordtimed/results.jsonl" \
    --out "$OUT/wordtimed-latency.json"
fi

# Optional realtime 30-minute low-CPU soak. It takes about 30 wall-clock minutes.
if [[ "${RUN_SOAK:-0}" == 1 ]]; then
  python3 research/runtime-opt/scripts/live_long_soak.py /tmp/tiny-long-30min.opus \
    --out "$OUT/soak30-lowcpu.json" --low-cpu --threads 4 --redecode-onset-ms "$CAND_ONSET_MS" --redecode-refresh-ms "$CAND_REFRESH_MS" --redecode-backoff-ms "$CAND_BACKOFF_MS" --redecode-warmup-ms "$CAND_WARMUP_MS" --final-beam "$CAND_FINAL_BEAM"
fi
