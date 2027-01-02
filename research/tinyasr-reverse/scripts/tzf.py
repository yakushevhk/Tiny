"""Pure-Python reader/writer for tinyasr .tzf files.

No torch dependency. numpy is required only for tensor decoding/quantization.
The layout documented here matches tinyasr src/model.rs and train/support/export_tzf2.py.
"""
from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from typing import BinaryIO, Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np

TRUNCATED = "truncated tinyasr model file"


class Reader:
    def __init__(self, f: BinaryIO):
        self.f = f
        self.pos = 0

    def read(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError(TRUNCATED)
        out_pos = self.pos
        self.pos += n
        return b

    def skip(self, n: int) -> int:
        out_pos = self.pos
        self.f.seek(n, os.SEEK_CUR)
        self.pos += n
        return out_pos

    def align4(self) -> None:
        self.skip((-self.pos) % 4)

    def u8(self) -> int:
        return self.read(1)[0]

    def u16(self) -> int:
        return struct.unpack("<H", self.read(2))[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def i32(self) -> int:
        return struct.unpack("<i", self.read(4))[0]

    def s(self) -> str:
        return self.read(self.u16()).decode("utf-8")


@dataclass
class TensorInfo:
    name: str
    integer: bool
    dims: List[int]
    bits: int = 0
    group: int = 0
    scale_type: int = 0  # 0=f32, 1=f16
    row: int = 0
    raw_off: int = 0
    raw_len: int = 0
    scale_off: int = 0
    scale_len: int = 0
    f32_off: int = 0
    f32_len: int = 0
    record_off: int = 0
    record_end: int = 0

    @property
    def values(self) -> int:
        out = 1
        for d in self.dims:
            out *= d
        return out

    @property
    def flat_row(self) -> int:
        if len(self.dims) < 2:
            return 1
        out = 1
        for d in self.dims[1:]:
            out *= d
        return out

    @property
    def stored_bytes(self) -> int:
        return self.f32_len if not self.integer else self.raw_len + self.scale_len

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "kind": "int" + str(self.bits) if self.integer else "f32",
            "dims": self.dims,
            "values": self.values,
            "group": self.group,
            "scale_type": "f16" if self.scale_type == 1 else "f32",
            "row_padded": self.row,
            "stored_bytes": self.stored_bytes,
            "raw_offset": self.raw_off if self.integer else self.f32_off,
            "raw_bytes": self.raw_len if self.integer else self.f32_len,
            "scale_offset": self.scale_off,
            "scale_bytes": self.scale_len,
        }


class Tzf:
    def __init__(self, path: str):
        self.path = path
        self.data = open(path, "rb").read()
        r = Reader(iter_bytes(self.data))
        self.magic = r.read(4).decode("ascii")
        if self.magic not in [f"TZF{i}" for i in range(1, 8)]:
            raise ValueError("not a TZF1..TZF7 file")
        self.cfg: Dict[str, int] = {}
        for _ in range(r.u32()):
            k = r.s(); self.cfg[k] = r.i32()
        self.text: Dict[str, str] = {}
        if self.magic not in ("TZF1", "TZF2"):
            for _ in range(r.u32()):
                k = r.s(); self.text[k] = r.s()
        self.tensors: Dict[str, TensorInfo] = {}
        self.tensor_order: List[str] = []
        v2 = self.magic != "TZF1"
        for _ in range(r.u32()):
            record_off = r.pos
            name = r.s()
            integer = bool(r.u8()) if v2 else False
            nd = r.u8()
            dims = [r.u32() for _ in range(nd)]
            n = int(np.prod(dims, dtype=np.int64)) if dims else 1
            info = TensorInfo(name=name, integer=integer, dims=dims)
            if not integer:
                r.align4()
                info.f32_off = r.skip(n * 4)
                info.f32_len = n * 4
            else:
                info.bits = r.u8()
                info.group = r.u32()
                info.scale_type = r.u8()
                if not dims or n == 0 or info.group == 0 or info.bits not in (4, 8):
                    raise ValueError("corrupted integer tensor header")
                r.align4()
                rows = dims[0]
                k = n // rows
                row = ((k + info.group - 1) // info.group) * info.group
                total = rows * row
                info.row = row
                info.raw_len = total if info.bits == 8 else (total + 1) // 2
                info.raw_off = r.skip(info.raw_len)
                r.align4()
                ns = total // info.group
                info.scale_len = ns * (2 if info.scale_type == 1 else 4)
                info.scale_off = r.skip(info.scale_len)
            info.record_off = record_off
            info.record_end = r.pos
            self.tensors[name] = info
            self.tensor_order.append(name)
        self.pieces = [r.s() for _ in range(r.u32())]
        self.end_offset = r.pos
        self.file_size = len(self.data)

    def manifest(self) -> dict:
        return {
            "path": self.path,
            "magic": self.magic,
            "file_size": self.file_size,
            "end_offset": self.end_offset,
            "trailing_bytes": self.file_size - self.end_offset,
            "cfg": self.cfg,
            "text": self.text,
            "tensor_count": len(self.tensor_order),
            "piece_count": len(self.pieces),
            "tensors": {k: self.tensors[k].as_dict() for k in self.tensor_order},
            "pieces": self.pieces,
        }

    def tensor(self, name: str) -> np.ndarray:
        """Decode one tensor to float32 numpy array in its logical shape."""
        info = self.tensors[name]
        if not info.integer:
            raw = self.data[info.f32_off:info.f32_off + info.f32_len]
            return np.frombuffer(raw, dtype="<f4").astype(np.float32).reshape(info.dims)
        raw = self.data[info.raw_off:info.raw_off + info.raw_len]
        sraw = self.data[info.scale_off:info.scale_off + info.scale_len]
        if info.scale_type == 1:
            scales = np.frombuffer(sraw, dtype="<u2").astype(np.uint16)
            scales = half_to_float(scales).astype(np.float32)
        else:
            scales = np.frombuffer(sraw, dtype="<f4").astype(np.float32)
        rows = info.dims[0]
        total = rows * info.row
        if info.bits == 8:
            codes = np.frombuffer(raw, dtype=np.int8).astype(np.float32)
        else:
            packed = np.frombuffer(raw, dtype=np.uint8)
            lo = (packed & 15).astype(np.int16) - 8
            hi = (packed >> 4).astype(np.int16) - 8
            codes = np.empty(len(packed) * 2, dtype=np.float32)
            codes[0::2] = lo
            codes[1::2] = hi
            codes = codes[:total]
        codes = codes.reshape(rows, info.row)
        scales = scales.reshape(rows, info.row // info.group)
        expanded = np.repeat(scales, info.group, axis=1)
        out = codes * expanded
        k = info.flat_row
        return out[:, :k].reshape(info.dims).astype(np.float32)


def iter_bytes(b: bytes):
    """Small file-like object used to keep parsing logic identical for bytes."""
    class Bytes:
        def __init__(self):
            self.p = 0
        def read(self, n):
            out = b[self.p:self.p+n]
            self.p += len(out)
            return out
        def seek(self, n, whence=os.SEEK_SET):
            if whence == os.SEEK_CUR:
                self.p += n
            elif whence == os.SEEK_SET:
                self.p = n
            else:
                raise ValueError("whence")
            return self.p
    return Bytes()


def half_to_float(h: np.ndarray) -> np.ndarray:
    """Vectorized IEEE float16 -> float32 without requiring numpy's float16 arithmetic."""
    return h.view(np.float16).astype(np.float32)


def quantize(x: np.ndarray, bits: int, group: int):
    """Reimplementation of fake_quant.py/export_tzf2.py.

    Returns (codes int8 rows x padded row, scales rows x row/group, scale_type).
    group=0 means one f32 scale per unpadded row; positive group means f16 group scales.
    """
    qmax = 2 ** (bits - 1) - 1
    shape = x.shape
    y = x.reshape(shape[0], -1).astype(np.float32)
    n, k = y.shape
    if group:
        pad = (-k) % group
        if pad:
            y = np.pad(y, ((0, 0), (0, pad)))
        z = y.reshape(n, -1, group)
        s = np.maximum(np.abs(z).max(-1, keepdims=True) / qmax, 1e-12).astype(np.float16)
        sf = s.astype(np.float32)
        c = np.clip(np.round(z / sf), -qmax, qmax).astype(np.int8).reshape(n, -1)
        return c, s.reshape(n, -1), 1
    z = y.reshape(n, -1, k)
    s = np.maximum(np.abs(z).max(-1, keepdims=True) / qmax, 1e-12).astype(np.float32)
    c = np.clip(np.round(z / s), -qmax, qmax).astype(np.int8).reshape(n, -1)
    return c, s.reshape(n, 1), 0


def pack_u16s(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<H", len(b)) + b


def pad4(buf: bytearray) -> None:
    buf.extend(b"\0" * (-len(buf) % 4))


def write_tzf(path: str, cfg: dict, text: dict, tensors: Iterable[Tuple[str, np.ndarray, int, int]], pieces: List[str], magic: str = "TZF3") -> None:
    """Write a TZF3+ file. tensors items: name, float array, bits, group (0=per-row)."""
    out = bytearray(magic.encode("ascii"))
    out.extend(struct.pack("<I", len(cfg)))
    for k, v in cfg.items():
        out.extend(pack_u16s(k)); out.extend(struct.pack("<i", int(v)))
    out.extend(struct.pack("<I", len(text)))
    for k, v in text.items():
        out.extend(pack_u16s(k)); out.extend(pack_u16s(v))
    tensors = list(tensors)
    out.extend(struct.pack("<I", len(tensors)))
    for name, arr, bits, group in tensors:
        arr = arr.astype(np.float32, copy=False) if arr.ndim == 0 else np.ascontiguousarray(arr.astype(np.float32))
        integer = arr.ndim >= 2 and bits in (4, 8)
        out.extend(pack_u16s(name))
        out.extend(struct.pack("<BB", int(integer), arr.ndim))
        out.extend(struct.pack(f"<{arr.ndim}I", *arr.shape))
        if not integer:
            pad4(out)
            out.extend(arr.astype("<f4").tobytes())
            continue
        eff_group = group if group else int(np.prod(arr.shape[1:], dtype=np.int64))
        codes, scales, st = quantize(arr, bits, group)
        out.extend(struct.pack("<BIB", bits, eff_group, st))
        pad4(out)
        cb = codes.ravel()
        if bits == 4:
            u = (cb.astype(np.int16) + 8).astype(np.uint8)
            if len(u) % 2:
                u = np.append(u, 0)
            out.extend((u[0::2] | (u[1::2] << 4)).astype(np.uint8).tobytes())
        else:
            out.extend(cb.astype(np.int8).tobytes())
        pad4(out)
        out.extend(scales.astype("<f2" if st else "<f4").tobytes())
    out.extend(struct.pack("<I", len(pieces)))
    for p in pieces:
        out.extend(pack_u16s(p))
    with open(path, "wb") as f:
        f.write(out)


def read_safetensors_f32(path: str) -> Tuple[Dict[str, np.ndarray], dict]:
    """Read a safetensors file containing F32 tensors. Preserves header insertion order."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        data = f.read()
    out = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        if v["dtype"] != "F32":
            raise ValueError(f"{k}: unsupported dtype {v['dtype']}")
        a, b = v["data_offsets"]
        arr = np.frombuffer(data[a:b], dtype="<f4").copy().reshape(v["shape"])
        out[k] = arr
    return out, header.get("__metadata__", {})
