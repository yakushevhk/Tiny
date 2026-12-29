# tinyasr Russian reverse-engineering pack

Полный разбор русской части `en-ru-uk.tzf`: бинарный формат, архитектура, tokenizer, веса, quantization, inference pipeline, TDT behavior, eval и экспериментальные патчи.

Главный документ: [`docs/REVERSE_RU.md`](docs/REVERSE_RU.md)

## Быстрый старт

```bash
# dump модели
python3 scripts/tzf_dump.py /path/to/en-ru-uk.tzf data/dump-en-ru-uk

# точная русская токенизация
python3 scripts/tokenize_ru.py ru 'Стоимость четыреста тысяч рублей, ChatGPT.'

# FLEURS eval
python3 scripts/fleurs_eval.py --models /path/to/en-ru-uk.tzf \
  --count 100 --jobs 4 --workdir data/fleurs100 --out data/fleurs100/results.json
```

## Скрипты

| script | назначение |
|---|---|
| `tzf.py` | pure-Python reader/writer/quantizer `.tzf`; byte-exact layout |
| `tzf_dump.py` | `manifest.json`, `tensors.csv`, `pieces.csv` |
| `tzf_extract.py` | деquantization selected/all tensors в `.npz` |
| `tzf_repack.py` | float32 checkpoint + original skeleton -> `.tzf`; default репак воспроизводит оригинал bit-identical |
| `quant_error.py` | relative L2/max/mean quantization error |
| `analyze_tokenizer.py` | классификация pieces и точные примеры tokenizer |
| `analyze_weights.py` | output rows, embeddings, biases, language vectors, nearest neighbors |
| `summarize_architecture.py` | инвентарь тензоров по encoder/decoder/joiner |
| `analyze_trace.py` | статистика `traceprobe` TDT output |
| `tokenize_ru.py` | CLI exact tokenization через `v5tok` |
| `fleurs_eval.py` | FLEURS Russian download/PCM16 conversion/WER |
| `compare_eval.py` | paired bootstrap сравнение результатов |
| `eval_errors.py` | substitutions/deletions/insertions aggregate |
| `concat_eval.py` | synthetic multi-sentence concat eval двух binaries |

## Rust examples

Копируются в `tinyasr/examples/`:

| example | назначение |
|---|---|
| `transcribe.rs` | file transcription CLI |
| `vadprobe.rs` | Silero probability/RMS per chunk |
| `tokenprobe.rs` | token/frame/time/logprob/piece dump через `Model::full()` |
| `traceprobe.rs` | greedy TDT duration/token trace |
| `contextprobe.rs` | plain vs context-biased transcription |

`tokenprobe`/`traceprobe` требуют `reference/tinyasr-debug-api.patch`. Быстрое применение к чистому checkout: `scripts/apply_rust_patches.sh /path/to/tinyasr`; добавь `--eou-fix` для экспериментального segmentation patch.

## Патчи

- `reference/tinyasr-debug-api.patch` — diagnostic API: `pub mod model`, `TraceStep`, `greedy_trace`.
- `reference/file-eou-pause-start.patch` — экспериментальный file pipeline fix: после EOU следующий piece начинается у начала паузы, а не глубоко внутри неё. Восстанавливает потерянные слова после короткой паузы. Не upstream-ready без дополнительного eval.

## Данные

В `data/` уже лежат результаты анализа: tokenizer/weights/architecture/quantization reports, corrected FLEURS100 eval, TDT trace и concat eval. Большие FLEURS WAV не включены: `fleurs_eval.py` скачивает и конвертирует их заново; есть только маленькие примеры в `data/examples/`. Float32 checkpoint не включён из-за размера; команда скачивания есть в `docs/REVERSE_RU.md`.
