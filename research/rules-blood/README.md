# TinyASR Rules/Blood R&D prototype (isolated)

This is a separate symbolic-recognition research prototype, not part of the production
Tiny application and not a neural-runtime replacement. The current implementation is an
explicit TZF container parser in pure Blood plus deterministic PCM16 WAV/energy/zero-crossing feature extraction, and an explicit DTW/template matching scaffold, currently 9 passing tests. Against the pinned local
`en-ru-uk.tzf` it reports TZF3, 805 tensors, 382 integer tensors, 63,260,574 logical
values, 3,104 pieces, 66 numeric settings and 4 text settings. The artifact file size is
38,257,705 bytes; summed tensor payload bytes excluding headers/padding are 38,167,728.
It does not perform real word recognition yet, and exact global equivalence with
TinyASR is not guaranteed.

Planned boundaries:

- extraction may inspect upstream weights offline for comparison/rule induction;
- the final symbolic runtime must not hide matrix/neural inference behind scripts;
- acoustic features, rejection, decision rules/templates, DTW/lexicon, partial/commit/final
  behavior, coverage and false accepts must be explicit and benchmarked on heldout data.

The DTW scaffold is infrastructure only: its current energy/zero-crossing features are far too weak for credible Russian word recognition, so coverage/false-accept/heldout metrics would be misleading until richer explicit spectral features and lexicon constraints exist.

## Current evaluation

`evaluation.json` is intentionally harsh: recognition coverage is 0% because no recognition
decisions exist yet. False accepts, rejection, heldout WER and latency are therefore not
measurable rather than zero/perfect. This is the correct negative result for the current
infrastructure-only stage; the DTW scaffold must not be represented as a Russian recognizer.
