# Upstream TinyASR release benchmark reproduction

This directory contains a reproducible benchmark harness for the **unmodified** upstream
`dkaraush/tinyasr` library at pinned commit `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`.
The harness clones upstream into a disposable local work tree, copies only the benchmark
example driver into that disposable tree, builds release mode, converts input locally to
16 kHz mono f32le, and writes machine-readable JSON.

No upstream source file is patched. No weights, private speech, copyrighted audio, or owner
clip are distributed. The local 13.96 s fast input is synthetic Piper speech digitally
tempo-shifted; it matches the owner-reported duration only for performance comparison and
is not the owner clip or natural human fast speech.

Example:

```bash
python3 research/upstream-bench/scripts/run_upstream_release_bench.py \
  /tmp/tiny-fast14-ru.wav \
  --out research/upstream-bench/results/upstream-fast14-local.json \
  --chunks 40,80,100,160,320
```

Interpretation cautions:

- per-push compute time is not live word latency;
- paced mode is wall-clock injection, not microphone capture;
- file and unpaced streaming measure throughput, while stable visible-word latency needs
  the word-timed corpus in `research/voice-agent/scripts/generate_word_timed_corpus.py`.

## Local 13.96 s synthetic fast result

Raw JSON: `results/upstream-fast14-local.json` on this Linux x86_64 VM. These are not owner-Mac
numbers and not per-word latency/WER.

| mode | beam/lowCPU/chunk | wall or elapsed | finish after audio | per-push compute p50/p95/max |
|---|---|---:|---:|---:|
| file | beam4 | 0.515 s (RTF 27.10x) | — | — |
| unpaced stream | beam4 lowCPU 100ms | 2.091 s | 0.195 s | 0.345/78.434/102.053 ms |
| unpaced stream | beam4 normal 100ms | 6.071 s | 0.208 s | 9.061/174.433/225.992 ms |
| unpaced stream | beam8 normal 100ms | 7.835 s | 0.435 s | 0.387/341.382/520.393 ms |
| paced stream | beam4 lowCPU 40ms | 14.191 s | 0.231 s | 0.294/56.876/117.438 ms |
| paced stream | beam4 lowCPU 80ms | 14.171 s | 0.211 s | 0.533/91.739/160.380 ms |
| paced stream | beam4 lowCPU 100ms | 14.176 s | 0.216 s | 0.558/87.937/103.335 ms |
| paced stream | beam4 lowCPU 160ms | 14.182 s | 0.222 s | 10.191/89.070/140.355 ms |
| paced stream | beam4 lowCPU 320ms | 14.190 s | 0.229 s | 12.360/106.965/117.856 ms |

The local VM is much slower than the owner-reported Mac file-mode number; do not compare absolute
numbers across hardware. Beam8 is slower and visibly worse on this synthetic fast input. Paced
finish-after-audio stays near 0.21-0.23 s for lowCPU beam4 across delivery chunk sizes here.
