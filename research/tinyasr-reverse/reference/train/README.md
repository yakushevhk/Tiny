# Training & Fine-Tuning Examples

These scripts show how to prepare data, train tokenizers, train new tinyasr models from scratch, fine-tune the float32 checkpoints in `checkpoints/float32/`, average checkpoints, run quantization-aware training (QAT), and export `.tzf.gz` runtime models.

There are two ASR model families across the shipped packs:
- **Zipformer + TDT/LSTM** (earlier packs; see `recipes/zipformer_tdt.json`)
- **Zapformer v10 c6** (newer packs; see `recipes/zapformer_c6.json`)

Check `checkpoints/manifest.json` and each model's `config.json` to see which architecture a pack uses.

## Environment

Use Linux with NVIDIA CUDA, a matching PyTorch / torchaudio / k2 installation, stock upstream [icefall](https://github.com/k2-fsa/icefall), and:

```bash
pip install -r train/requirements.txt
git clone https://github.com/k2-fsa/icefall.git
pip install -e icefall --no-deps
# (Or pass --icefall-root /path/to/icefall or ICEFALL_ROOT=/path/to/icefall)
```

GPU memory depends on duration batching (`--max-duration`); start with `--max-duration 600` and increase after a successful step.

All tinyasr-specific model, trainer, QAT, and exporter code is bundled directly in this folder:
- `train/zapformer_v10/` and `train/zipformer_v9a/`: custom Zapformer v10 and Zipformer v9a model & trainer recipes (no patches to upstream `icefall` core are required)
- `train/support/`: `v5tok.py` tokenizer wrapper, `fake_quant.py`, `qat_unwrap.py`, `tdt/` (TDT loss + NeMo CUDA kernel), and Zipformer TZF exporter (`export_tzf2.py`)
- `train/export_tzf_zapformer.py`: Zapformer TZF7 exporter (`.pt` or `.safetensors` → `.tzf`)

## 1. Prepare Data

Prepare separate training and validation JSONL files. Audio must be mono 16 kHz; transcripts retain capitalization and punctuation. Optional `start` and `duration` fields select a segment inside a longer recording:

```json
{"audio": "audio/001.wav", "text": "Hello, world!", "id": "001"}
```

Convert JSONL files into Lhotse cut manifests and a mixture file:

```bash
python3 train/prepare_cuts.py --input train.jsonl --lang en \
  --out-cuts data/train.jsonl.gz --out-mix data/mix.json
python3 train/prepare_cuts.py --input valid.jsonl --lang en \
  --out-cuts data/valid.jsonl.gz
```

Mixture files map absolute cut-manifest paths to sampling weights. Add general-domain speech replay when adapting to a narrow domain, and keep evaluation clips out of both training and checkpoint selection.

## 2. Tokenizer

When fine-tuning an existing pack, keep its exact tokenizer (`checkpoints/float32/<model>/tokenizer/`) and language ordering.

When training a **new model**, train one SentencePiece block per language and set `tokenizer_size` in your recipe JSON to match:

```bash
python3 train/train_tokenizer.py --text training_text.txt \
  --output-dir tok/en --size 1024
```

## 3. Train or Fine-Tune

Pass `--dry-run` first to print the exact trainer command without creating an experiment directory.

### Train a new Zapformer model from scratch

```bash
python3 train/run.py \
  --config train/recipes/zapformer_c6.json --exp-dir exp/new_en \
  --tok-dir tok --langs en --mix data/mix.json --dev data/valid.jsonl.gz \
  --gpus 0 --end-step 16000 --cooldown 2500 --lr-scale 0.8
```

### Fine-tune an original float32 Zapformer checkpoint

```bash
EXP_DIR="$PWD/exp/finetune" INIT_CKPT="$PWD/checkpoints/float32/bn/model.safetensors" \
TOK_DIR="$PWD/checkpoints/float32/bn/tokenizer" MIX_JSON="$PWD/data/mix.json" \
DEV_CUTS="$PWD/data/valid.jsonl.gz" MODEL_LANGS=bn GPUS=0 \
bash train/finetune.sh --dry-run
```

Remove `--dry-run` to execute. This initializes a fresh optimizer state (not a bit-for-bit resume). Copy and edit the recipe JSON (`CONFIG=...`) if changing vocabulary size, architecture, or decoder settings.

### Fine-tune a dequantized checkpoint

For packs whose float32 file is `model.dequantized.safetensors` (or if you expand a `.tzf.gz` file yourself with `dequantize.py --training-layout`), pass `--partial-init` so the trainer loads compatible tensors while initializing training-only auxiliary heads:

```bash
# Optional: dequantize a .tzf.gz runtime file into training layout
python3 train/dequantize.py models/he.tzf.gz --output-dir /tmp/he-float --training-layout

# Fine-tune with --partial-init
EXP_DIR="$PWD/exp/finetune_he" INIT_CKPT="$PWD/checkpoints/float32/he/model.dequantized.safetensors" \
TOK_DIR="$PWD/checkpoints/float32/he/tokenizer" MIX_JSON="$PWD/data/mix.json" \
DEV_CUTS="$PWD/data/valid.jsonl.gz" MODEL_LANGS=he GPUS=0 \
bash train/finetune.sh --partial-init --dry-run
```

Inspect the loaded/missing-tensor report before committing to a long run.

## 4. Checkpoint Averaging, QAT, and Export

### Averaging the last checkpoints

Averaging the weights of the last 3–5 checkpoints saved during the learning-rate cooldown phase (uniform weight averaging / "model soup") reliably smooths out step-to-step variance, improves WER/CER over any single checkpoint, and produces a cleaner float32 starting point before quantization-aware training (QAT).

Use `train/checkpoint.py` to average model weights in float32 (optimizer state is excluded):

```bash
python3 train/checkpoint.py exp/float/checkpoint-{4500,5000,5500,6000}.pt \
  --output exp/float/avg.pt --step 6000
```

Pick checkpoints from the cooldown tail where validation loss has plateaued; averaging checkpoints from much earlier high-LR steps usually hurts accuracy. You can also average the last few checkpoints after QAT before exporting.

### QAT and export

For Zapformer models, `qat_and_export.sh` averages the selected float32 checkpoints, runs a short INT4 group-64 QAT phase (`all=4g64,join=8,dec=8,embed=8` with frozen decoder/joiner), and exports a compressed `.tzf.gz` runtime model using `train/export_tzf_zapformer.py`:

```bash
EXP_DIR="$PWD/exp/float" QAT_DIR="$PWD/exp/qat" \
TOK_DIR="$PWD/checkpoints/float32/bn/tokenizer" MIX_JSON="$PWD/data/mix.json" \
DEV_CUTS="$PWD/data/valid.jsonl.gz" MODEL_LANGS=bn GPUS=0 \
SOUP_CKPTS=4500,5000,5500,6000 QAT_STEPS=1500 \
OUT_TZF="$PWD/exports/bn.tzf.gz" \
bash train/qat_and_export.sh
```

For Zipformer models (`recipes/zipformer_tdt.json`), export with `train/support/export_tzf2.py`:

```bash
V5_LANGS=en,ru,uk python3 train/support/export_tzf2.py \
  exp/qat/checkpoint-6000.pt checkpoints/float32/en-ru-uk/tokenizer \
  exports/en-ru-uk.tzf all=4g64,join=8,dec=8,embed=8
gzip -9 -n exports/en-ru-uk.tzf
```

Validate both streaming and full-context recognition after export against your baseline quantized model.
