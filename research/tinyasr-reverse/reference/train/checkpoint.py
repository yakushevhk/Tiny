#!/usr/bin/env python3
"""Average or slim tensor-only checkpoints; floating tensors are saved in float32."""
import argparse
from pathlib import Path


def load(path):
    import torch
    if Path(path).suffix == '.safetensors':
        from safetensors.torch import load_file
        return load_file(str(path))
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    return checkpoint.get('model', checkpoint)


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--step', type=int, default=1000)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Refusing to overwrite {args.output}')
    state = None
    for path in args.inputs:
        current = load(path)
        if not current or any(not torch.is_tensor(v) for v in current.values()):
            parser.error(f'{path} is not a tensor state dict')
        if state is None:
            state = {k: v.float().clone() if v.is_floating_point() else v.clone() for k, v in current.items()}
        else:
            if state.keys() != current.keys():
                parser.error(f'{path}: tensor keys differ')
            for k, v in current.items():
                if state[k].shape != v.shape:
                    parser.error(f'{path}: shape mismatch for {k}')
                if v.is_floating_point():
                    state[k].add_(v.float())
                elif not torch.equal(state[k], v):
                    parser.error(f'{path}: non-floating buffer differs: {k}')
    for k, v in state.items():
        if v.is_floating_point():
            v.div_(len(args.inputs))
            if not torch.isfinite(v).all():
                parser.error(f'Non-finite tensor: {k}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=state, batch_idx_train=args.step, cur_epoch=1,
                    best_train_epoch=1, best_valid_epoch=1,
                    best_train_loss=float('inf'), best_valid_loss=float('inf')), args.output)
    print(args.output)


if __name__ == '__main__':
    main()
