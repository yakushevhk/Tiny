# Offline TinyASR instrumentation copy

This directory is an isolated research-only copy of the pinned Apache-2.0 `vendor/tinyasr` sources. It exists so activation/alignment tracing can expose private encoder/decoder/joiner internals without changing the production bridge, verified neural path, model, or weights.

Rules:

- never use this copy in the final Pure Blood runtime;
- never treat teacher activations or dense neural execution as rule-only inference;
- trace output must carry model/audio/tensor provenance;
- production `vendor/tinyasr` remains byte-for-byte unchanged.
