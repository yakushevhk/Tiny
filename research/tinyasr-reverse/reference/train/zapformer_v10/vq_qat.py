"""4D Vector Quantization QAT (VQ-QAT) parametrization for Zipformer2 (`<= 20 MiB .tzf.gz` target).

Supports:
  - 2.0-bit 4D-VQ (`k1=256, k2=0`): 1 byte -> 4 weights via 256x4 learnable codebook (1 KiB L1-resident!)
  - 3.0-bit 4D-RVQ (`k1=256, k2=16`): 12 bits -> 4 weights via 2-stage residual codebooks
  - Optional per-row (`group=0`) or grouped (`group=128`) fp16 scales
  - Joint weight (STE) + codebook (direct grad) optimization: `w_eff = w_q + (w - w.detach())`
  - Optional exact gzip-9 byte size measurement of the full quantized model!
"""
import gzip
import io
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as P


@torch.no_grad()
def _kmeans_4d(wn: torch.Tensor, k: int, iters: int = 20, seed: int = 42, zero_centroid: bool = True) -> torch.Tensor:
    """Fast GPU k-means on (N, 4) float32 tensor. Optionally pins centroid 0 to [0,0,0,0] for gzip compressibility."""
    N = wn.shape[0]
    g = torch.Generator(device=wn.device)
    g.manual_seed(seed)
    n_sub = min(N, 65536)
    sub = wn[torch.randint(0, N, (n_sub,), generator=g, device=wn.device)]
    idx = torch.randint(0, n_sub, (k,), generator=g, device=wn.device)
    C = sub[idx].clone()
    if zero_centroid:
        C[0].zero_()
    for _ in range(iters):
        # Fast squared L2: ||x||^2 + ||c||^2 - 2 x c^T
        d = torch.cdist(sub, C)
        a = d.argmin(dim=1)
        Cn = torch.zeros_like(C)
        cnt = torch.zeros(k, device=wn.device)
        Cn.index_add_(0, a, sub)
        cnt.index_add_(0, a, torch.ones_like(a, dtype=torch.float32))
        m = cnt > 0
        if zero_centroid:
            m[0] = False
        C[m] = Cn[m] / cnt[m].unsqueeze(1)
    return C


class VQ4DParam(nn.Module):
    """Differentiable 4D-VQ / 4D-RVQ weight parametrization with jointly trained codebooks + STE."""

    def __init__(self, w_init: torch.Tensor, k1: int = 256, k2: int = 0, group: int = 0,
                 refresh_every: int = 1, zero_centroid: bool = True, skip_init: bool = False):
        super().__init__()
        self.k1 = k1
        self.k2 = k2
        self.group = group
        self.refresh_every = refresh_every
        self.zero_centroid = zero_centroid
        self._step = 0

        dev = w_init.device
        if skip_init:
            self.C1 = nn.Parameter(torch.zeros(k1, 4, device=dev))
            self.C2 = nn.Parameter(torch.zeros(k2, 4, device=dev)) if k2 > 0 else None
        else:
            x, s, orig_shape, orig_cols, pad = self._prep(w_init.float())
            wn = (x / s).reshape(-1, 4)
            C1 = _kmeans_4d(wn, k1, iters=20, zero_centroid=zero_centroid)
            self.C1 = nn.Parameter(C1.to(dev))
            self.C1.lr_scale = 0.5
            if k2 > 0:
                with torch.no_grad():
                    a1 = self._assign(wn, C1)
                    res = wn - C1[a1]
                    C2 = _kmeans_4d(res, k2, iters=15, zero_centroid=zero_centroid)
                self.C2 = nn.Parameter(C2.to(dev))
                self.C2.lr_scale = 0.5
            else:
                self.C2 = None

        self.register_buffer("_last_a1", torch.empty(0, dtype=torch.uint8), persistent=False)
        self.register_buffer("_last_a2", torch.empty(0, dtype=torch.uint8), persistent=False)

    def _prep(self, w: torch.Tensor):
        orig_shape = w.shape
        x = w.reshape(orig_shape[0], -1)
        orig_cols = x.shape[1]
        align = self.group if self.group > 0 else 4
        pad = (-orig_cols) % align
        if pad:
            x = F.pad(x, (0, pad))
        if self.group > 0:
            x = x.reshape(orig_shape[0], -1, self.group)
            s = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8).half().float()
        else:
            # Per-row scale (only 1 fp16 per output channel!)
            s = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8).half().float()
        return x, s, orig_shape, orig_cols, pad

    @staticmethod
    @torch.no_grad()
    def _assign(wn: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
        # Chunked exact nearest-centroid assignment: ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x c^T
        N = wn.shape[0]
        c_sq = (C * C).sum(dim=1).unsqueeze(0)  # (1, K)
        ct = C.T.contiguous()
        out = torch.empty(N, dtype=torch.long, device=wn.device)
        BS = 65536
        for i in range(0, N, BS):
            ch = wn[i:i + BS]
            # ||x||^2 doesn't affect argmin over k!
            dist = c_sq - 2.0 * (ch @ ct)
            out[i:i + BS] = dist.argmin(dim=1)
        return out

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        x, s, orig_shape, orig_cols, pad = self._prep(w.float())
        wn = (x / s).reshape(-1, 4)

        recompute = (not self.training) or (self._last_a1.numel() != wn.shape[0]) or (self._step % self.refresh_every == 0)
        if recompute:
            a1 = self._assign(wn.detach(), self.C1.detach())
            if self.k1 <= 256:
                self._last_a1 = a1.to(torch.uint8)
        else:
            a1 = self._last_a1.long()

        C1 = self.C1.float()
        if self.zero_centroid:
            # Keep centroid 0 pinned near zero for high gzip compression
            C1 = torch.cat([torch.zeros_like(C1[:1]), C1[1:]], dim=0)
        rec = F.embedding(a1, C1)

        if self.C2 is not None:
            res = (wn - rec).detach()
            if recompute:
                a2 = self._assign(res, self.C2.detach())
                if self.k2 <= 256:
                    self._last_a2 = a2.to(torch.uint8)
            else:
                a2 = self._last_a2.long()
            C2 = self.C2.float()
            if self.zero_centroid:
                C2 = torch.cat([torch.zeros_like(C2[:1]), C2[1:]], dim=0)
            rec = rec + F.embedding(a2, C2)

        if self.training:
            self._step += 1

        w_q = (rec.reshape(x.shape) * s).reshape(orig_shape[0], -1)[:, :orig_cols].reshape(orig_shape)
        # Joint STE (to w) + direct gradient (to C1, C2):
        w_eff = w_q + (w.float() - w.float().detach())
        return w_eff.to(w.dtype)

    @torch.no_grad()
    def export_packed_bytes(self, w: torch.Tensor) -> bytes:
        """Pack exact quantized representation (scales + codebooks + uint8/nibble indices) to measure exact gzip size."""
        x, s, orig_shape, orig_cols, pad = self._prep(w.float())
        wn = (x / s).reshape(-1, 4)
        C1 = self.C1.float()
        if self.zero_centroid:
            C1 = torch.cat([torch.zeros_like(C1[:1]), C1[1:]], dim=0)
        a1 = self._assign(wn, C1).to(torch.uint8).cpu().numpy()
        buf = io.BytesIO()
        buf.write(s.half().cpu().numpy().tobytes())
        buf.write(C1.half().cpu().numpy().tobytes())
        buf.write(a1.tobytes())
        if self.C2 is not None:
            C2 = self.C2.float()
            if self.zero_centroid:
                C2 = torch.cat([torch.zeros_like(C2[:1]), C2[1:]], dim=0)
            res = wn - C1[a1.astype(np.int64)]
            a2 = self._assign(res, C2).to(torch.uint8).cpu().numpy()
            # Pack two 4-bit indices per byte
            if a2.size % 2 == 1:
                a2 = np.concatenate([a2, np.zeros(1, dtype=np.uint8)])
            packed_a2 = (a2[0::2] & 0xF) | ((a2[1::2] & 0xF) << 4)
            buf.write(C2.half().cpu().numpy().tobytes())
            buf.write(packed_a2.tobytes())
        return buf.getvalue()


def attach_vq_qat(model: nn.Module, scheme: str = "vq20m_a", skip_init: bool = False):
    """Attach VQ-QAT / int4-QAT parametrizations to all shipped 2D+ weights of a Zipformer2 model.
    Schemes:
      - vq20m_a: S2-S4 ALL -> 2.0b 4D-VQ (row scale); S0/1/5 + dec/join -> int4 g128; embed -> int8
      - vq20m_b: S2-S4 FFN -> 2.0b 4D-VQ (row scale); S2-S4 attn/conv -> 3.0b 4D-RVQ (row scale); S0/1/5 + dec/join -> int4 g128
    """
    import os, sys
    from pathlib import Path
    _sup = os.environ.get("TRAINING_ROOT") or str(Path(__file__).resolve().parents[1] / "support")
    if _sup not in sys.path:
        sys.path.insert(0, _sup)
    from fake_quant import fake_quant as _fq

    class _FQ4(nn.Module):
        def __init__(self, bits, group):
            super().__init__()
            self.bits, self.group = bits, group
        def forward(self, w):
            return w + (_fq(w.detach(), self.bits, self.group) - w).detach()

    stats = {}
    for mn, mod in list(model.named_modules()):
        if mn.startswith(("simple_am_proj", "simple_lm_proj")):
            continue
        # Handle both standard .weight and LSTM weight_ih_l0 / weight_hh_l0
        for pname in list(mod._parameters.keys()):
            if "weight" not in pname:
                continue
            w = mod._parameters.get(pname)
            if w is None or w.dim() < 2 or w.numel() < 1024:
                continue
            full_name = f"{mn}.{pname}" if mn else pname
            is_s234 = any(f"encoders.{s}." in full_name for s in (2, 3, 4))
            is_ffn = "feed_forward" in full_name
            is_dw = "depthwise_conv" in full_name
            if is_dw:
                continue  # tiny 1D depthwise kernels stay fp16/int8

            grp = 128 if "g128" in scheme else (64 if "g64" in scheme else 0)
            if is_s234 and (scheme.startswith("vq20m_a") or (scheme.startswith("vq20m_b") and is_ffn)):
                P.register_parametrization(mod, pname, VQ4DParam(w.data, k1=256, k2=0, group=grp, refresh_every=2, skip_init=skip_init))
                key = f"vq2b_g{grp}"
            elif is_s234 and scheme.startswith("vq20m_b"):
                P.register_parametrization(mod, pname, VQ4DParam(w.data, k1=256, k2=16, group=grp, refresh_every=2, skip_init=skip_init))
                key = f"vq3b_g{grp}"
            elif full_name.startswith("encoder_embed."):
                P.register_parametrization(mod, pname, _FQ4(8, 0))
                key = "int8_row"
            else:
                P.register_parametrization(mod, pname, _FQ4(4, 64))
                key = "int4_g64"
            stats[key] = stats.get(key, 0) + w.numel()
    return stats
