"""Read the shipped TZF3–7 tensors without importing a training framework.

Returned weights use runtime names/layouts. In Zapformer exports, stack projection
scales are already folded into weights. Training-time vocab aliases can differ.
"""
import gzip
import math
import struct
from pathlib import Path
import numpy as np


class Reader:
    def __init__(self, data):
        self.data, self.pos = data, 0

    def take(self, n):
        if n < 0 or self.pos + n > len(self.data):
            raise ValueError('Truncated model')
        result = self.data[self.pos:self.pos+n]
        self.pos += n
        return result

    def number(self, fmt):
        return struct.unpack('<' + fmt, self.take(struct.calcsize('<' + fmt)))[0]

    def string(self):
        return self.take(self.number('H')).decode('utf-8')

    def align(self):
        self.take(-self.pos % 4)


def unpack_codes(raw, bits):
    if bits == 8:
        return np.frombuffer(raw, dtype=np.int8).astype(np.float32)
    if bits != 4:
        raise ValueError(f'Unsupported quantization: {bits} bits')
    packed = np.frombuffer(raw, dtype=np.uint8)
    codes = np.empty(len(packed)*2, dtype=np.float32)
    codes[0::2] = (packed & 15).astype(np.float32)-8
    codes[1::2] = (packed >> 4).astype(np.float32)-8
    return codes


def read_tzf(path):
    path = Path(path)
    data = gzip.open(path, 'rb').read() if path.suffix == '.gz' else path.read_bytes()
    r = Reader(data)
    magic = r.take(4).decode('ascii')
    if magic not in ('TZF3', 'TZF4', 'TZF5', 'TZF6', 'TZF7'):
        raise ValueError(f'Unsupported model format: {magic}')
    cfg, text, state, storage = {}, {}, {}, {}
    for _ in range(r.number('I')):
        key = r.string()
        cfg[key] = r.number('i')
    for _ in range(r.number('I')):
        key = r.string()
        text[key] = r.string()
    for _ in range(r.number('I')):
        key = r.string()
        kind, ndim = r.number('B'), r.number('B')
        shape = [r.number('I') for _ in range(ndim)]
        count = math.prod(shape)
        if key in state or not all(shape):
            raise ValueError(f'Invalid tensor: {key}')
        if kind == 0:
            r.align()
            state[key] = np.frombuffer(r.take(count*4), dtype='<f4').copy().reshape(shape)
            storage[key] = {'kind': 'float32'}
        elif kind == 1:
            bits, group, st = r.number('B'), r.number('I'), r.number('B')
            if not shape or bits not in (4, 8) or group < 1 or st not in (0, 1):
                raise ValueError(f'Invalid quantization: {key}')
            rows, cols = shape[0], math.prod(shape[1:])
            padded = (cols+group-1)//group*group
            r.align()
            raw = r.take((rows*padded*bits+7)//8)
            r.align()
            scales = np.frombuffer(r.take(rows*padded//group*(2 if st else 4)),
                                   dtype='<f2' if st else '<f4').astype(np.float32)
            weights = unpack_codes(raw, bits)[:rows*padded].reshape(-1, group)*scales[:, None]
            state[key] = weights.reshape(rows, padded)[:, :cols].copy().reshape(shape)
            storage[key] = {'kind': 'quantized', 'bits': bits, 'group': group,
                            'scale_type': 'float16' if st else 'float32'}
        else:
            raise ValueError(f'Unknown tensor storage: {kind}')
        if not np.isfinite(state[key]).all():
            raise ValueError(f'Non-finite tensor: {key}')
    pieces = [r.string() for _ in range(r.number('I'))]
    if r.pos != len(data):
        raise ValueError('Unexpected trailing model bytes')
    return dict(format=magic, runtime_config=cfg, text_config=text, tokens=pieces,
                tensor_storage=storage), state
