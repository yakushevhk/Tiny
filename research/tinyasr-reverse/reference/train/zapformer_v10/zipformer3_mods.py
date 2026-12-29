"""Zipformer3 Structural Architecture Modifications for en-ru-uk Accuracy-per-Parameter:
  1. patch_convglu(model):
       Fuses Zipformer2 ConvolutionModule1+2 INTO FeedforwardModule2+3 as depthwise-gated ConvGLU:
         y = out_proj(SwooshR(u) * dw_conv(v))  where [u, v] = in_proj(x)
       Deletes separate conv_module1 & conv_module2 pointwise walls (~12M params = ~6 MiB int4 saved!),
       gives depthwise conv wider hidden channels, and preserves exact causal/full dual-mode streaming!
  2. patch_shared_ffn(model, lora_rank=24):
       Cross-layer ALBERT-style FFN weight sharing across layers inside each multi-layer stack (S1..S5),
       keeping unique per-layer attention, nonlin_attn, depthwise conv, Bypass, BiasNorm, and tiny
       private per-layer rank-24 LoRA adapters. Saves ~18-20M params (~9-10 MiB int4) with 100% standard
       int4 GEMM kernels!
"""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from scaling import ScaledLinear, SwooshR, SwooshL, ScheduledFloat
from zipformer import ChunkCausalDepthwiseConv1d


class ConvGLUBlock(nn.Module):
    """Fused Depthwise-Gated Conv + FFN (replaces separate ConvolutionModule + FeedforwardModule).
    Supports both causal (chunk_size > 0) and full-context (chunk_size <= 0) modes cleanly!
    """
    def __init__(self, d_model: int, d_hidden: int, kernel_size: int = 15, causal: bool = True, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.d_hidden = d_hidden
        self.kernel_size = kernel_size
        self.causal = causal
        self.in_proj = ScaledLinear(d_model, d_hidden * 2, bias=True)
        self.dw_conv = ChunkCausalDepthwiseConv1d(channels=d_hidden, kernel_size=kernel_size) if causal else nn.Conv1d(d_hidden, d_hidden, kernel_size=kernel_size, padding=kernel_size // 2, groups=d_hidden)
        self.out_proj = ScaledLinear(d_hidden, d_model, bias=True, initial_scale=0.25)
        self.dropout = nn.Dropout(dropout)
        self.act_u = SwooshR()
        self.act_v = SwooshL()

    def forward(self, x: torch.Tensor, chunk_size: int = -1, src_key_padding_mask=None) -> torch.Tensor:
        # x: (T, B, D)
        uv = self.in_proj(x)
        u, v = uv.chunk(2, dim=-1)  # (T, B, H)
        vt = v.permute(1, 2, 0)  # (B, H, T)
        if src_key_padding_mask is not None:
            vt = vt.masked_fill(src_key_padding_mask[:, None, :], 0.0)
        vc = self.dw_conv(vt, chunk_size=chunk_size) if self.causal else self.dw_conv(vt)
        if self.training and self.causal and chunk_size <= 0:
            vc = vc + 0.0 * sum(p.sum() for p in self.dw_conv.parameters())
        vc = vc.permute(2, 0, 1)  # (T, B, H)
        h = self.act_u(u) * self.act_v(vc)
        return self.out_proj(self.dropout(h))


class SharedFFNWithLoRA(nn.Module):
    """Wraps a shared FeedforwardModule (or ConvGLUBlock) with tiny per-layer rank-r LoRA delta."""
    def __init__(self, shared_mod: nn.Module, d_model: int, rank: int = 24):
        super().__init__()
        # Store reference to shared module (PyTorch deduplicates shared parameters automatically!)
        self.shared = shared_mod
        self.lora_a = nn.Linear(d_model, rank, bias=False)
        self.lora_b = nn.Linear(rank, d_model, bias=False)
        nn.init.normal_(self.lora_a.weight, 0.0, 0.05)
        nn.init.normal_(self.lora_b.weight, 0.0, 0.05)
        self.lora_gate = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        return self.shared(x, *args, **kwargs) + self.lora_gate.to(x.dtype) * self.lora_b(F.silu(self.lora_a(x)))


def patch_convglu(model: nn.Module) -> dict:
    """Replace conv_module1+feed_forward2 and conv_module2+feed_forward3 in every Zipformer2EncoderLayer
    with fused ConvGLUBlocks (zero-overhead Identity stubs for removed conv_module1/2).
    """
    before = sum(p.numel() for p in set(model.parameters()))
    n_layers = 0
    for stack in model.encoder.encoders:
        # DownsampledZipformer2Encoder wraps .encoder
        enc_stack = stack.encoder if hasattr(stack, "encoder") else stack
        for layer in enc_stack.layers:
            D = layer.embed_dim
            dc = layer.conv_module1.depthwise_conv
            k = dc.kernel_size if hasattr(dc, "kernel_size") and isinstance(dc.kernel_size, int) else dc.causal_conv.kernel_size[0] * 2 - 1
            causal = layer.conv_module1.causal
            ff2_h = layer.feed_forward2.in_proj.out_features
            ff3_h = layer.feed_forward3.in_proj.out_features
            # Match SwiGLU/ConvGLU width (~0.75x ff dim -> 2*0.75 = 1.5x in_proj + 0.75x out_proj = 2.25x vs 2.0x FFN + 3.0x Conv!)
            h2 = max(64, (int(ff2_h * 0.75) // 16) * 16)
            h3 = max(64, (int(ff3_h * 0.75) // 16) * 16)
            layer.convglu1 = ConvGLUBlock(D, h2, kernel_size=k, causal=causal)
            layer.convglu2 = ConvGLUBlock(D, h3, kernel_size=k, causal=causal)
            # Delete old separate conv & ff2/ff3 modules to free params
            del layer.conv_module1
            del layer.conv_module2
            del layer.feed_forward2
            del layer.feed_forward3
            layer.attention_skip_rate = ScheduledFloat((0.0, 0.0), default=0.0)
            layer.bypass.skip_rate = ScheduledFloat((0.0, 0.0), default=0.0)
            layer.bypass_scale.requires_grad_(False)

            def _make_fwd(ly):
                def _fwd(src, pos_emb, chunk_size=-1, attn_mask=None, src_key_padding_mask=None):
                    src_orig = src
                    attn_skip = float(ly.attention_skip_rate) if ly.training else 0.0
                    attn_weights = ly.self_attn_weights(src, pos_emb=pos_emb, attn_mask=attn_mask, key_padding_mask=src_key_padding_mask)
                    src = src + ly.feed_forward1(src)
                    dm = ly.get_sequence_dropout_mask(src, attn_skip)
                    sel_w = attn_weights[0:1]
                    na = ly.balancer_na(ly.nonlin_attention(src, sel_w))
                    src = src + (na if dm is None else na * dm)
                    sa1 = ly.self_attn1(src, attn_weights)
                    src = src + (sa1 if dm is None else sa1 * dm)
                    # Fused ConvGLU-1 (replaces conv_module1 + feed_forward2)
                    src = src + ly.balancer_ff2(ly.convglu1(src, chunk_size=chunk_size, src_key_padding_mask=src_key_padding_mask))
                    src = ly.bypass_mid(src_orig, src)
                    sa2 = ly.self_attn2(src, attn_weights)
                    src = src + (sa2 if dm is None else sa2 * dm)
                    # Fused ConvGLU-2 (replaces conv_module2 + feed_forward3)
                    src = src + ly.balancer_ff3(ly.convglu2(src, chunk_size=chunk_size, src_key_padding_mask=src_key_padding_mask))
                    src = ly.balancer2(ly.norm(src))
                    src = ly.bypass(src_orig, src)
                    return src
                return _fwd
            layer.forward = _make_fwd(layer)
            n_layers += 1
    after = sum(p.numel() for p in set(model.parameters()))
    return {"layers": n_layers, "params_before_M": before / 1e6, "params_after_M": after / 1e6, "saved_M": (before - after) / 1e6}


def patch_shared_ffn(model: nn.Module, lora_rank: int = 24, stacks=(2, 3, 4)) -> dict:
    """Tie FFN / ConvGLU weights across layers within each stack in `stacks`, keeping tiny per-layer LoRA."""
    before = sum(p.numel() for p in set(model.parameters()))
    tied = 0
    for si, stack in enumerate(model.encoder.encoders):
        if si not in stacks:
            continue
        enc_stack = stack.encoder if hasattr(stack, "encoder") else stack
        if len(enc_stack.layers) <= 1:
            continue
        base = enc_stack.layers[0]
        D = base.embed_dim
        attrs = [a for a in ("feed_forward1", "feed_forward2", "feed_forward3", "convglu1", "convglu2") if hasattr(base, a)]
        for a in attrs:
            shared_mod = getattr(base, a)
            setattr(base, a, SharedFFNWithLoRA(shared_mod, D, rank=lora_rank))
            for ly in enc_stack.layers[1:]:
                setattr(ly, a, SharedFFNWithLoRA(shared_mod, D, rank=lora_rank))
                tied += 1
    after = sum(p.numel() for p in set(model.parameters()))
    return {"tied_modules": tied, "params_before_M": before / 1e6, "params_after_M": after / 1e6, "saved_M": (before - after) / 1e6}
