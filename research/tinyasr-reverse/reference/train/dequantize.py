#!/usr/bin/env python3
"""Expand a shipped ASR model into explicitly labeled float32 runtime weights."""
import argparse
import hashlib
import json
from pathlib import Path
from model_io import read_tzf


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', type=Path)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--training-layout', action='store_true', help='Undo projection folding and remove unused vocabulary padding')
    a = p.parse_args()
    from safetensors.numpy import save_file, load_file
    import numpy as np
    out = a.output_dir/'model.dequantized.safetensors'
    if out.exists():
        p.error(f'Refusing to overwrite {out}')
    config, weights = read_tzf(a.model)
    transforms = []
    if a.training_layout:
        if config['text_config'].get('arch') == 'zapformer':
            for key, value in weights.items():
                if key.startswith('encoder.encoders.') and key.endswith('.proj.weight'):
                    weights[key] = value / np.float32((value.shape[1] ** -0.5) / 0.3)
            for key, value in weights.items():
                if value.shape == (1,) and key.rsplit('.', 1)[-1] in {'ballast_frames', 'ballast_rms', 'eps', 'g', 'offset', 'scale'}:
                    weights[key] = value.reshape(())
            transforms.append('restored scalar parameter shapes and unfolded Zapformer stack projection scales')
        cfg, tokens = config['runtime_config'], config['tokens']
        size, shared = cfg.get('lang_size', 0), cfg['shared']
        if size:
            keep = list(range(shared))
            for start in range(shared, len(tokens), size):
                if set(tokens[start:start+size]) != {'<unused>'}:
                    keep.extend(range(start, min(start+size, len(tokens))))
            if len(keep) != len(tokens):
                for key in ('decoder.embedding.weight', 'joiner.output_linear.weight', 'joiner.output_linear.bias'):
                    if key in weights and weights[key].shape[0] == len(tokens):
                        weights[key] = weights[key][keep].copy()
                transforms.append('removed exporter-only unused vocabulary blocks')
    a.output_dir.mkdir(parents=True, exist_ok=True)
    save_file(weights, str(out), metadata={
        'format': 'numpy', 'precision': 'float32', 'weight_origin': 'dequantized',
        'source': a.model.name,
        'layout': 'training' if a.training_layout else 'runtime',
        'warning': 'Expanded quantized runtime weights; original pre-quantization precision is not recoverable.'})
    loaded = load_file(str(out))
    assert weights.keys() == loaded.keys()
    assert all(np.array_equal(weights[k], loaded[k]) for k in weights)
    (a.output_dir/'runtime_config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2)+'\n')
    provenance = dict(weight_origin='dequantized', source=a.model.name,
        source_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),
        sha256=hashlib.sha256(out.read_bytes()).hexdigest(), tensor_count=len(weights),
        layout='training' if a.training_layout else 'runtime', transforms=transforms,
        note='Use matching architecture/tokenizers and partial initialization for missing training-only heads.')
    (a.output_dir/'dequantization.json').write_text(json.dumps(provenance, indent=2)+'\n')
    print(out)


if __name__ == '__main__':
    main()
