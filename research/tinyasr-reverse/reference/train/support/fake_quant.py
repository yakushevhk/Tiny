"""Weight fake-quantization helpers for quantization-aware training (QAT) and TZF export.

Scheme syntax examples:
  "all=8"                         every weight int8 per row
  "all=4g64,join=8,dec=8,embed=8" int4 group-64 encoder, int8 per-row joiner/decoder/embed
"""
import re
import torch

PARTS = [
    ("ff", r"feed_forward"),
    ("conv", r"conv_module"),
    ("nla", r"nonlin_attention"),
    ("attn", r"self_attn"),
    ("embed", r"^encoder_embed"),
    ("dec", r"^decoder"),
    ("join", r"^joiner"),
]


def part(name: str) -> str:
    for p, rx in PARTS:
        if re.search(rx, name):
            return p
    return "rest"


def parse(scheme: str) -> dict:
    out = {}
    for item in scheme.split(","):
        k, v = item.split("=")
        m = re.fullmatch(r"(\d+)(?:g(\d+))?", v)
        out[k] = (int(m.group(1)), int(m.group(2) or 0))
    return out


def fake_quant(w: torch.Tensor, bits: int, group: int) -> torch.Tensor:
    if bits >= 16:
        return w
    q = 2 ** (bits - 1) - 1
    shape = w.shape
    x = w.reshape(shape[0], -1).float()
    if group:
        n = x.shape[1]
        pad = (-n) % group
        if pad:
            x = torch.nn.functional.pad(x, (0, pad))
        x = x.reshape(shape[0], -1, group)
        s = (x.abs().amax(-1, keepdim=True) / q).clamp_min(1e-12).half().float()
        y = (x / s).round().clamp(-q, q) * s
        y = y.reshape(shape[0], -1)[:, :n]
    else:
        s = (x.abs().amax(-1, keepdim=True) / q).clamp_min(1e-12)
        y = (x / s).round().clamp(-q, q) * s
    return y.reshape(shape).to(w.dtype)
