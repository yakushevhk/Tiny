# TinyASR Rules/Blood R&D prototype (isolated)

This is a separate symbolic-recognition research prototype, not part of the production
Tiny application and not a neural-runtime replacement. The current implementation is an
explicit TZF container parser in pure Blood plus deterministic PCM16 WAV/energy/zero-crossing feature extraction, and an explicit DTW/template matching scaffold, currently 25 passing tests. Against the pinned local
`en-ru-uk.tzf` it reports TZF3, 805 tensors, 382 integer tensors, 63,260,574 logical
values, 3,104 pieces, 66 numeric settings and 4 text settings. The artifact file size is
38,257,705 bytes; summed tensor payload bytes excluding headers/padding are 38,167,728.
It does not perform real Russian word recognition; exact global equivalence with
TinyASR is not guaranteed. Synthetic finite-lexicon tone tests are infrastructure evidence only.

Planned boundaries:

- extraction may inspect upstream weights offline for comparison/rule induction;
- the final symbolic runtime must not hide matrix/neural inference behind scripts;
- acoustic features, rejection, decision rules/templates, DTW/lexicon, partial/commit/final
  behavior, coverage and false accepts must be explicit and benchmarked on heldout data.

The current cepstral/DTW layer is infrastructure only: synthetic tone templates can be matched, but there is no licensed broad Russian template lexicon or speaker/heldout evidence, so coverage/false-accept/WER claims would be misleading.

## Explicit signal/rule layer added

The prototype now includes deterministic Taylor sin/cos and log approximations, an explicit
radix-2 Fourier power spectrum, mel-frequency triangular filterbank log energies, DCT-II MFCC-style cepstral features,
energy/ZCR voice activity, offline bounded-silence segmentation, DTW template matching with
distance/margin rejection, finite-lexicon isolated recognition, streaming partial/commit/final simulation, and exact linear joiner-argmax inequality evaluation for externally supplied hidden vectors. It passes 25/25
pure Blood tests. One exact synthetic tone template is recognized and silence is rejected in
unit tests; this is not Russian word recognition. External MFCC reference parity, non-16 kHz parameterization, licensed broad
Russian templates, and real heldout quality metrics remain missing.

## Current evaluation

`evaluation.json` is intentionally harsh: Russian word recognition coverage is 0%. Synthetic
tone template matching exists only as infrastructure evidence. Corpus false-accept/rejection
rates, heldout WER and speech latency are therefore not measurable rather than zero/perfect;
the scaffold must not be represented as a Russian recognizer.
