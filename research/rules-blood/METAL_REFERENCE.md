# tinyasr.blood Metal reference audit

Pinned upstream reference: `https://github.com/mahimairaja/tinyasr.blood` at
`4bb8cb6bc3c6c031d87e17141e7be017ef6de11a` (audit date 2026-12-31). The reference is
Apache-2.0 by its author mahimairaja; its `LICENSE` and `NOTICE` must be preserved with any copied
or derived code, and it must not be misrepresented as Cognition/Tiny original work. It is itself an
independent Apache-2.0 port of `dkaraush/tinyasr` (also Apache-2.0), with an MIT-derived Metal bridge
noticed upstream. This document is an audit only: no reference code or binaries are vendored here.

## What the reference is — and is not

The reference is a **neural inference engine**, not a weights-to-rules extraction. It dequantizes and
executes the pretrained TinyASR network. It is useful to this project as an offline, source-readable
oracle for tensor layout, encoder/decoder math, token/frame traces, buffer management, and boundary
logic. It cannot be used in the final Pure Blood rules runtime because that runtime must not contain
neural/ML inference, ONNX, dense hidden layers, or teacher fallback.

The README performance claim means audio-duration/wall-time, not speedup over the original engine.
The owner's supplied measurements are consistent with the source: one 608 s English recording on an
M4 16 GB machine, model load included, silence-cut mode about 3 s versus 3.9 s for TinyASR CPU
(about 1.3x), and 20 s chopping about 1.5 s versus 2.3 s (about 1.53x). The reported word agreement
is engine agreement, not human-transcript WER. Linux uses a CPU emulator/stub, so no Metal speed
claim applies to this Linux VM. macOS Metal validation remains BLOCKED without an authorized macOS
machine.

## Source/file map

| File | Role observed in source | Relevance to rules work |
|---|---|---|
| `tzf.blood` | TZF1–TZF7 parser; reads config/text/tensors/BPE pieces; dequantizes int4/int8 to f32, while retaining int8 row codes/scales for compatible rows | Confirms independent TZF layout interpretation and gives a source-readable oracle for tensor names/shapes/checksums |
| `fbank.blood` | 16 kHz framing, FFT, mel filterbank, log-mel features | Useful comparison for deterministic frontend structure, although it is the neural input frontend rather than our symbolic MFCC frontend |
| `encoder.blood` | Full-context CPU Zipformer2: embedding convolutions, ConvNeXt/BiasNorm, six Zipformer2 stacks, attention/convolution/feed-forward, output downsampling, hard language vector row 0 | Offline activation/trace oracle only; full-context and neural, not causal production rules |
| `gpu_encoder.blood` | Uploads encoder weights once, preallocates scratch, batches equal-length pieces, async `encode_start`/`encode_end`, uploads positional encodings, hard language row 0 | Algorithmic lessons: persistent buffers, bounded scratch, batching, explicit shape auditing |
| `dev.blood` | Metal/CPU-emulator device abstraction, buffer allocation/upload/download, kernel dispatch, microphone bridge; contains CPU emulator kernels | Useful preallocation/caching ideas; GPU and neural execution not allowed in rules runtime |
| `kernels.metal`, `kernels_embed.blood` | Tiled matmul/half kernels, attention/softmax, GLU/convolution, BiasNorm, downsample, GPU RNN-T greedy/beam | Metal-only implementation evidence; cannot validate on Linux and not symbolic rules |
| `rnnt.blood` | Stateless token-context prediction network and joiner math; greedy RNN-T decoding | Useful mathematical cross-check, but see incompatibility: our Russian model also has an LSTM correction path |
| `gdec.blood` | GPU beam/greedy decoder; `search_t` can yield token/frame pairs | Token/frame provenance is potentially useful offline, but shape/vocab restrictions block our Russian model unchanged |
| `head.blood` | Optional end-of-utterance head over encoder/decoder state | Neural boundary oracle only; not usable in final runtime |
| `vad.blood` | Manually executes Silero VAD ONNX conv/LSTM weights | Explicitly neural VAD; may calibrate offline boundaries but is forbidden in rules runtime |
| `pieces.blood` | Speech-flag compression, token/frame to word timing, punctuation/pause heuristics, sentence pieces | Useful explicit boundary/word-time ideas if separated from neural scores |
| `live.blood` | Incremental display state, freezing/committing text, full-context redecode/second pass, correction display | UX/state-machine ideas only; redecode is non-causal and neural |
| `gmain.blood` | CLI/check commands (`check`, `check2`, `fbcheck`, `vadcheck`, `headcheck`, `beambench`), `--time`, batching, transcribe/live commands | Useful offline conformance harness patterns (`TA_ENC_FILE`, `TA_KPROF`, `TA_HALF`) |
| `metal_bridge.m`, `metal_stub.c` | macOS Metal/AVFoundation bridge and Linux stub | No Linux GPU evidence; macOS execution blocked here |
| `reference/*.rs`, `scripts/bench.sh` | Small comparison harnesses; limited repeats and non-paced simulated live comparison | Not sufficient evidence for live production latency |

## Compatibility with the exact Russian model

Our frozen model is `models/en-ru-uk.tzf`, SHA256
`78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69`, TZF3. Relevant facts from the
existing tensor inventory:

- vocabulary/output rows: **3104** (`joiner.output_linear.weight [3104,512]`, bias `[3104]`);
- decoder embedding: **3104 x 512**;
- stateless conv exists (`decoder.conv.weight [512,4,2]`), but the model also has an LSTM correction
  stack (`decoder.lstm.weight_ih_l0`, `weight_hh_l0`, biases, projection, gate);
- joiner encoder/decoder projections are 512 x 512 int8 rows;
- language embedding is `[16,192]` int4 in our inventory;
- output duration head is `[5,512]`.

The reference GPU decoder imposes `r.ids.len() <= 1088`, `context <= 8`, width 512, and int8 row
storage. The hard 1088-row assumption is incompatible with the 3104-token Russian model without a
careful kernel/local-memory/indexing audit. In addition, `rnnt.blood` implements the stateless conv
prediction path and does not implement the Russian model's LSTM correction path, so even a widened
kernel would not be exact teacher equivalence. The hardcoded language row 0 must also be verified
against the multilingual `lang_embed` layout before any trace is trusted.

Therefore this reference cannot currently replace the already validated upstream teacher for Russian.
It may still be ported/audited offline in the future, but any activation/token trace must first be
compared exactly against the upstream teacher on locked licensed Russian validation rows.

## What can help the Pure Blood rules project

Allowed uses:

1. Offline source-readable oracle for tensor names, quantization layout, token/frame provenance,
   activation plateaus, blank/duration margins, and boundary examples.
2. Algorithmic implementation ideas with no neural math copied into runtime: persistent scratch,
   avoiding repeated allocation, cached transform tables, bounded buffers, explicit shape checks,
   token/frame evidence in traces, and careful batch/pacing instrumentation.
3. Explicit boundary/display state ideas from `pieces.blood`/`live.blood` after reimplementing them
   as deterministic symbolic rules.

Forbidden in the final rules runtime:

1. Executing Zipformer/RNN-T/LSTM/Silero or any other neural/ML graph;
2. ONNX or external teacher calls;
3. Hidden dense weight matrices or a GPU/CPU emulator carrying model inference;
4. Claiming Metal/macOS performance from this Linux run.

## Current project-relevant conclusion

The reference validates that a pure Blood implementation can manage low-level DSP/inference buffers
efficiently, but it does not solve the owner's main problem: converting pretrained teacher behavior
into explicit symbolic acoustic/lexical rules. The main line remains teacher-guided extraction and
explicit Pure Blood decoding. The reference's immediate value is methodological (offline oracle and
systems practices), not a production runtime shortcut.
