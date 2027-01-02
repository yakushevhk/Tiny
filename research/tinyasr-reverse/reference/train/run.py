#!/usr/bin/env python3
"""Example launcher for the custom Icefall recipes. --dry-run prints the command."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--icefall-root', type=Path, default=None, help='Optional path to upstream k2-fsa/icefall checkout if not pip-installed')
    p.add_argument('--training-root', type=Path, default=here / 'support')
    for name in ('config', 'exp-dir', 'tok-dir', 'mix', 'dev'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--init', type=Path)
    p.add_argument('--partial-init', action='store_true', help='Initialize matching tensors via v5-init; training-only heads may be new')
    p.add_argument('--langs', required=True)
    p.add_argument('--gpus', default='0')
    p.add_argument('--start-step', type=int, default=0)
    p.add_argument('--end-step', type=int, default=16000)
    p.add_argument('--cooldown', type=int, default=2500)
    p.add_argument('--lr-scale', type=float, default=0.30)
    p.add_argument('--max-duration', type=int, default=1200)
    p.add_argument('--save-every', type=int, default=500)
    p.add_argument('--master-port', type=int, default=12355)
    p.add_argument('--qat', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    if not 0 <= a.start_step < a.end_step or not 0 < a.cooldown <= a.end_step-a.start_step:
        p.error('Require 0 <= start < end and 0 < cooldown <= end-start')
    if a.start_step and not a.init:
        p.error('--start-step requires --init')
    if a.qat and (not a.init or not a.start_step):
        p.error('QAT requires --init and a positive --start-step')
    for key, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, key, value.expanduser().resolve())
    config = json.loads(a.config.read_text())
    recipe = here / config['recipe']
    args = dict(config['args'])
    args.update({'world-size': len(a.gpus.split(',')), 'master-port': a.master_port,
                 'num-epochs': 1, 'start-epoch': 1, 'start-batch': a.start_step,
                 'exp-dir': str(a.exp_dir), 'v5-tok-dir': str(a.tok_dir),
                 'v5-mix': str(a.mix), 'v5-valid': str(a.dev),
                 'manifest-dir': str(a.training_root/'data/fbank'),
                 'v5-max-steps': a.end_step, 'v5-steps-per-epoch': a.end_step,
                 'v5-cooldown': f'{a.end_step-a.cooldown},{a.cooldown},1e-5',
                 'v5-lr-scale': a.lr_scale, 'max-duration': a.max_duration,
                 'save-every-n': a.save_every, 'v5-distill': 0})
    if a.qat:
        args['qat-scheme'] = 'all=4g64,join=8,dec=8,embed=8'
    if a.init and not a.start_step:
        p.error('Use a positive --start-step to fine-tune. Omit --init for training from scratch.')
    env = os.environ.copy()
    env.update({str(k): str(v) for k, v in config.get('env', {}).items()})
    env.update(CUDA_VISIBLE_DEVICES=a.gpus, TRAINING_ROOT=str(a.training_root),
               V5_RECIPE=config['recipe'], V5_LANGS=a.langs,
               V5_TOK_DIR=str(a.tok_dir), V5_TOK_SIZE=str(config['tokenizer_size']),
               V5_OWN_PIECES=env.get('V5_OWN_PIECES', a.langs),
               V5_TOK_ALIAS=env.get('V5_TOK_ALIAS', ''), V5_BPE_DROPOUT='0.0',
               LHOTSE_DUR_TOL='30.0', NCCL_NVLS_ENABLE='0', OMP_NUM_THREADS='1')
    py_paths = [a.training_root, a.training_root/'tdt']
    if a.icefall_root is not None:
        py_paths.insert(0, a.icefall_root)
    env['PYTHONPATH'] = os.pathsep.join(map(str, py_paths)) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    if a.qat:
        env['V5_FREEZE_DEC_JOIN'] = '1'
    if a.partial_init:
        if not a.init:
            p.error('--partial-init requires --init')
        args['v5-init'] = str(a.exp_dir/'init.pt')
        # Partial initialization is a new run; older recipes cannot combine it
        # with a missing checkpoint at start-batch > 0.
        steps = a.end_step - a.start_step
        args.update({'start-batch': 0, 'v5-max-steps': steps,
                     'v5-steps-per-epoch': steps,
                     'v5-cooldown': f'{steps-a.cooldown},{a.cooldown},1e-5'})
    command = [sys.executable, str(recipe/'train.py')]
    for k, v in args.items():
        command.extend(['--' + k, str(v)])
    print(shlex.join(command), flush=True)
    if a.dry_run:
        return
    for path in (recipe/'train.py', a.tok_dir, a.mix, a.dev, a.training_root/'v5tok.py'):
        if not path.exists():
            p.error(f'Missing training dependency: {path}')
    if a.exp_dir.exists() and any(a.exp_dir.iterdir()):
        p.error('Use an empty experiment directory; this example does not resume optimizer state')
    a.exp_dir.mkdir(parents=True, exist_ok=True)
    if a.init:
        subprocess.run([sys.executable, str(Path(__file__).with_name('checkpoint.py')),
                        str(a.init), '--output', str(a.exp_dir/('init.pt' if a.partial_init else f'checkpoint-{a.start_step}.pt')),
                        '--step', str(a.start_step)], check=True)
    (a.exp_dir/'launch.json').write_text(json.dumps({'command': command,
        'environment': {k: v for k, v in env.items() if k.startswith(('V5_', 'V9_'))}}, indent=2)+'\n')
    subprocess.run(command, cwd=recipe.parent, env=env, check=True)


if __name__ == '__main__':
    main()
