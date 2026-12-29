# Environment

Python scripts need:

```bash
pip install -r requirements.txt
```

External tools:

- `ffmpeg` for `fleurs_eval.py` audio conversion;
- Rust/cargo для rust-examples;
- tinyasr repo: https://github.com/dkaraush/tinyasr;
- runtime files `en-ru-uk.tzf` and `silero_vad.onnx`;
- optional `tinypar.tpar` для paragraph formatting.

Float32 checkpoint для weight/quantization/repack analysis скачивается отдельно с HuggingFace; точная команда в `docs/REVERSE_RU.md`.
