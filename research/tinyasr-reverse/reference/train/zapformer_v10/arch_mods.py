"""Two novel, low-overhead Zipformer2 architectural upgrades for en-ru-uk:
  1. `patch_ctxjoin(model)`:
       - 5-tap depthwise boundary-context residual conv on 25Hz encoder_out (causal 3-tap when chunk > 0)
       - Multiplicative Gated Joiner: h = tanh(e + p + g_mul * (e * sig(W_pg p) + p * sig(W_eg e)))
       - Per-language decoder + joiner FiLM conditioning (en/ru/uk)
     Total overhead: +0.55M params (~+0.25 MiB int4). Exact Step-0 identity with v9u_86500!
  2. `patch_recyc(model)`:
       - Self-Conditioned 2-Pass Deliberation INSIDE the same 66M Zipformer2 encoder (full-context pass only).
       - Pass 1 (no_grad) -> soft frame posteriors using existing joiner.encoder_proj + joiner.output_linear (0 new head params!)
         -> soft hypothesis embeddings E_hyp = P_nonblank @ decoder.embedding (0 new emb params!)
         -> Linear(512 -> 192) + zero-init scalar gate added to 50Hz encoder_embed output -> Pass 2 through same encoder!
     Total overhead: +0.10M params (~+0.05 MiB int4), 0% streaming compute cost!
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _Gate(nn.Module):
    def __init__(self, init=0.0, shape=(1,), lr_scale=50.0):
        super().__init__()
        self.g = nn.Parameter(torch.full(shape, float(init)))
        self.lr_scale = lr_scale

    def forward(self, dtype):
        return self.g.to(dtype)


def patch_ctxjoin(model: nn.Module, n_langs: int = 16, lr_scale: float = 15.0) -> int:
    enc_dim = model.joiner.encoder_proj.in_features
    dec_dim = model.joiner.decoder_proj.in_features
    j_dim = model.joiner.encoder_proj.out_features

    # 1. Local boundary-context depthwise conv on 25 Hz encoder output
    ctx_conv = nn.Conv1d(enc_dim, enc_dim, kernel_size=5, padding=2, groups=enc_dim, bias=True)
    nn.init.normal_(ctx_conv.weight, 0.0, 0.02)
    nn.init.zeros_(ctx_conv.bias)
    ctx_conv.lr_scale = lr_scale
    model.lab_ctx_conv = ctx_conv
    model.lab_ctx_gate = _Gate(0.0, (1,), lr_scale=10.0)

    # Track chunk_size from encoder
    enc = model.encoder
    orig_get_chunk = enc.get_chunk_info
    enc._lab_last_cs = -1
    def _wrapped_chunk():
        cs, lc = orig_get_chunk()
        enc._lab_last_cs = cs
        return cs, lc
    enc.get_chunk_info = _wrapped_chunk

    orig_fwd_enc = model.forward_encoder
    def _fwd_enc(x, x_lens):
        out, out_lens = orig_fwd_enc(x, x_lens)
        # out: (N, T, C)
        xt = out.transpose(1, 2)
        if getattr(model.encoder, "_lab_last_cs", -1) > 0:
            # Strictly causal 3-tap slice of the 5-tap kernel (taps 0..2 = t-2, t-1, t)
            w_c = model.lab_ctx_conv.weight[:, :, :3]
            c_out = F.conv1d(F.pad(xt, (2, 0)), w_c, model.lab_ctx_conv.bias, groups=enc_dim)
        else:
            c_out = model.lab_ctx_conv(xt)
        out = out + model.lab_ctx_gate(out.dtype) * c_out.transpose(1, 2)
        return out, out_lens
    model.forward_encoder = _fwd_enc

    # 2. Per-language decoder + joiner FiLM (en/ru/uk directly in joiner!)
    model.lab_lang_gamma = nn.Embedding(n_langs, j_dim)
    model.lab_lang_beta = nn.Embedding(n_langs, j_dim)
    nn.init.zeros_(model.lab_lang_gamma.weight)
    nn.init.zeros_(model.lab_lang_beta.weight)
    model.lab_lang_gamma.lr_scale = lr_scale
    model.lab_lang_beta.lr_scale = lr_scale

    # 3. Multiplicative Gated Joiner
    j = model.joiner
    j.lab_pg = nn.Linear(j_dim, j_dim, bias=True)
    j.lab_eg = nn.Linear(j_dim, j_dim, bias=True)
    nn.init.normal_(j.lab_pg.weight, 0.0, 0.02); nn.init.zeros_(j.lab_pg.bias)
    nn.init.normal_(j.lab_eg.weight, 0.0, 0.02); nn.init.zeros_(j.lab_eg.bias)
    j.lab_pg.lr_scale = lr_scale
    j.lab_eg.lr_scale = lr_scale
    j.lab_mul_gate = _Gate(0.0, (1,), lr_scale=10.0)
    j._model_ref = [model]

    def _forward_tdt(encoder_out, decoder_out, project_input: bool = True):
        if project_input:
            e = j.encoder_proj(encoder_out)
            p = j.decoder_proj(decoder_out)
        else:
            e = encoder_out
            p = decoder_out
        g = j.lab_mul_gate(e.dtype)
        # Multiplicative cross-gating between acoustics e and linguistic state p
        cross = e * torch.sigmoid(j.lab_pg(p)) + p * torch.sigmoid(j.lab_eg(e))
        h = e + p + g * cross
        m_ref = j._model_ref[0]
        lid = getattr(m_ref, "_v5_lang", None)
        if lid is not None:
            # Broadcast lid (N,) to match h (N, ..., J)
            sh = [lid.shape[0]] + [1] * (h.ndim - 2) + [h.shape[-1]]
            gam = m_ref.lab_lang_gamma(lid).view(*sh).to(h.dtype)
            bet = m_ref.lab_lang_beta(lid).view(*sh).to(h.dtype)
            h = h * (1.0 + gam) + bet
        h = torch.tanh(h)
        return j.output_linear(h), j.duration_linear(h)

    j.forward_tdt = _forward_tdt
    n_new = sum(p.numel() for p in [
        *model.lab_ctx_conv.parameters(), *model.lab_ctx_gate.parameters(),
        *model.lab_lang_gamma.parameters(), *model.lab_lang_beta.parameters(),
        *j.lab_pg.parameters(), *j.lab_eg.parameters(), *j.lab_mul_gate.parameters()
    ])
    return n_new


def patch_recyc(model: nn.Module, lr_scale: float = 20.0, tok_drop: float = 0.15) -> int:
    in_dim = model.encoder.encoder_dim[0]   # 192 (50 Hz)
    dec_dim = model.decoder.embedding.embedding_dim  # 512

    model.lab_recyc_proj = nn.Linear(dec_dim, in_dim, bias=True)
    nn.init.normal_(model.lab_recyc_proj.weight, 0.0, 0.02)
    nn.init.zeros_(model.lab_recyc_proj.bias)
    model.lab_recyc_proj.lr_scale = lr_scale
    model.lab_recyc_gate = _Gate(0.0, (1,), lr_scale=10.0)
    model.lab_recyc_norm = nn.LayerNorm(dec_dim)
    model.lab_recyc_norm.lr_scale = lr_scale

    from icefall.utils import make_pad_mask

    def _fwd_enc_recyc(x: torch.Tensor, x_lens: torch.Tensor):
        # 1. Embed once at 50 Hz
        e50, e50_lens = model.encoder_embed(x, x_lens)
        lid = getattr(model, "_v5_lang", None)
        if lid is not None:
            e50 = e50 + model.lang_embed(lid).unsqueeze(1).to(e50.dtype)
        pad_mask = make_pad_mask(e50_lens)

        # Peek chunk_size for this batch
        cs, lc = model.encoder.get_chunk_info()
        orig_gc = model.encoder.get_chunk_info
        model.encoder.get_chunk_info = lambda: (cs, lc)
        try:
            if cs > 0:
                # Streaming mode: single pass, 0% overhead!
                enc_out, enc_lens = model.encoder(e50.permute(1, 0, 2), e50_lens, pad_mask)
                enc_out = enc_out.permute(1, 0, 2)
                # Touch recyc params with 0.0 during training so DDP/grad checks stay clean
                if model.training:
                    z = (model.lab_recyc_proj.weight.sum() + model.lab_recyc_gate.g.sum() + model.lab_recyc_norm.weight.sum()) * 0.0
                    enc_out = enc_out + z.to(enc_out.dtype)
                torch._assert_async(torch.all(enc_lens > 0))
                return enc_out, enc_lens

            # Full-context mode (cs < 0): Pass 1 (no_grad) -> soft token embeddings -> Pass 2!
            with torch.no_grad():
                h1, h1_lens = model.encoder(e50.permute(1, 0, 2), e50_lens, pad_mask)
                h1 = h1.permute(1, 0, 2)  # (N, T25, 512)
                # Reuse existing joiner.encoder_proj + joiner.output_linear to get frame-aligned token posteriors!
                j_in = torch.tanh(model.joiner.encoder_proj(h1))
                logits = model.joiner.output_linear(j_in).float()  # (N, T25, V)
                mask = getattr(model, "_v5_mask", None)
                if mask is not None:
                    logits = logits + mask.unsqueeze(1)
                probs = torch.softmax(logits, dim=-1)  # (N, T25, V)
                # Zero out blank prob (id=0) so silent frames inject zero lexical noise, keep non-blank mass!
                probs_nb = probs.clone()
                probs_nb[..., 0] = 0.0
                # Soft frame-aligned lexical embedding via existing decoder.embedding (0 extra emb params!)
                emb_w = model.decoder.embedding.weight.float()  # (V, 512)
                e_hyp25 = torch.matmul(probs_nb, emb_w)  # (N, T25, 512)
                if model.training and tok_drop > 0:
                    keep_m = (torch.rand(e_hyp25.shape[:2], device=e_hyp25.device) > tok_drop).unsqueeze(-1).float()
                    e_hyp25 = e_hyp25 * keep_m
                # Upsample 25 Hz -> 50 Hz to align with e50 (N, T50, 192)
                e_hyp50 = e_hyp25.repeat_interleave(2, dim=1)[:, :e50.size(1), :]

            # Inject detached Pass-1 lexical hypothesis into 50 Hz input and run Pass 2 through the SAME 66M encoder!
            fb = model.lab_recyc_proj(model.lab_recyc_norm(e_hyp50.to(e50.dtype)))
            e50_p2 = e50 + model.lab_recyc_gate(e50.dtype) * fb
            enc_out, enc_lens = model.encoder(e50_p2.permute(1, 0, 2), e50_lens, pad_mask)
            enc_out = enc_out.permute(1, 0, 2)
            torch._assert_async(torch.all(enc_lens > 0))
            return enc_out, enc_lens
        finally:
            model.encoder.get_chunk_info = orig_gc

    model.forward_encoder = _fwd_enc_recyc
    n_new = sum(p.numel() for p in [
        *model.lab_recyc_proj.parameters(), *model.lab_recyc_gate.parameters(), *model.lab_recyc_norm.parameters()
    ])
    return n_new


def patch_ctx_langdec(model: nn.Module, n_langs: int = 16, lr_scale: float = 10.0) -> int:
    enc_dim = model.joiner.encoder_proj.in_features
    dec_dim = model.joiner.decoder_proj.in_features
    # 1. 5-tap boundary-context depthwise conv on 25 Hz encoder_out (causal 3-tap in streaming)
    ctx_conv = nn.Conv1d(enc_dim, enc_dim, kernel_size=5, padding=2, groups=enc_dim, bias=True)
    nn.init.normal_(ctx_conv.weight, 0.0, 0.02)
    nn.init.zeros_(ctx_conv.bias)
    ctx_conv.lr_scale = lr_scale
    model.lab_ctx_conv = ctx_conv
    model.lab_ctx_gate = _Gate(0.0, (1,), lr_scale=10.0)

    enc = model.encoder
    orig_get_chunk = enc.get_chunk_info
    enc._lab_last_cs = -1
    def _wrapped_chunk():
        cs, lc = orig_get_chunk()
        enc._lab_last_cs = cs
        return cs, lc
    enc.get_chunk_info = _wrapped_chunk

    orig_fwd_enc = model.forward_encoder
    def _fwd_enc(x, x_lens):
        out, out_lens = orig_fwd_enc(x, x_lens)
        xt = out.transpose(1, 2)
        if getattr(model.encoder, "_lab_last_cs", -1) > 0:
            w_c = model.lab_ctx_conv.weight[:, :, :3]
            c_out = F.conv1d(F.pad(xt, (2, 0)), w_c, model.lab_ctx_conv.bias, groups=enc_dim)
        else:
            c_out = model.lab_ctx_conv(xt)
        out = out + model.lab_ctx_gate(out.dtype) * c_out.transpose(1, 2)
        return out, out_lens
    model.forward_encoder = _fwd_enc

    # 2. Per-language decoder vector (TZF4 lang_dec, natively supported by tinyasr Rust!)
    model.lang_dec = nn.Embedding(n_langs, dec_dim)
    nn.init.zeros_(model.lang_dec.weight)
    model.lang_dec.lr_scale = lr_scale
    orig_dec_fwd = model.decoder.forward
    model.decoder._model_ref = [model]
    def _dec_fwd(*a, **kw):
        y = orig_dec_fwd(*a, **kw)
        m_ref = model.decoder._model_ref[0]
        lid = getattr(m_ref, "_v5_lang", None)
        if lid is not None:
            y = y + m_ref.lang_dec(lid).unsqueeze(1).to(y.dtype)
        return y
    model.decoder.forward = _dec_fwd

    return sum(p.numel() for p in [*model.lab_ctx_conv.parameters(), *model.lab_ctx_gate.parameters(), *model.lang_dec.parameters()])


def patch_unet_bridge(model: nn.Module, n_langs: int = 16, lr_scale: float = 15.0, gate_lr_scale: float = 25.0) -> int:
    """Zipformer2 Inter-Stack Un-Truncation Bridges + 25Hz Cross-Scale SwiGLU Mixer + lang_dec.
    FIXED for Icefall ScaledAdam: all weight matrices use std=0.05 (healthy param_rms!) multiplied by
    1D scalar _Gate(0.0) (which bypasses ScaledAdam param_rms scaling!), guaranteeing exact Step-0
    identity AND fast wakeup from Step 1!
    """
    enc = model.encoder
    dims = list(enc.encoder_dim)
    assert dims == [192, 256, 384, 512, 384, 256], f"Unexpected encoder_dim: {dims}"

    # 1. Dropped-channel & fine-acoustic bridges into S4 (384) and S5 (256)
    enc.lab_br_s3_to_s4 = nn.Linear(128, 384, bias=False)
    enc.lab_br_hi_to_s5 = nn.Linear(256, 256, bias=False)
    enc.lab_br_s0_to_s5 = nn.Linear(192, 256, bias=False)
    for m in (enc.lab_br_s3_to_s4, enc.lab_br_hi_to_s5, enc.lab_br_s0_to_s5):
        nn.init.normal_(m.weight, 0.0, 0.05)
        m.lr_scale = lr_scale
    enc.lab_g_s3s4 = _Gate(0.0, (1,), lr_scale=gate_lr_scale)
    enc.lab_g_his5 = _Gate(0.0, (1,), lr_scale=gate_lr_scale)
    enc.lab_g_s0s5 = _Gate(0.0, (1,), lr_scale=gate_lr_scale)

    orig_get_chunk = enc.get_chunk_info
    enc._lab_last_cs = -1
    def _wrapped_chunk():
        cs, lc = orig_get_chunk()
        enc._lab_last_cs = cs
        return cs, lc
    enc.get_chunk_info = _wrapped_chunk

    from zipformer import convert_num_channels
    import warnings
    def _enc_forward(x, x_lens, src_key_padding_mask=None):
        outputs = []
        feature_masks = [1.0] * len(enc.encoder_dim) if (torch.jit.is_scripting() or torch.jit.is_tracing()) else enc.get_feature_masks(x)
        chunk_size, left_context_chunks = enc.get_chunk_info()
        attn_mask = None if (torch.jit.is_scripting() or torch.jit.is_tracing()) else enc._get_attn_mask(x, chunk_size, left_context_chunks)
        for i, module in enumerate(enc.encoders):
            ds = enc.downsampling_factor[i]
            if i == 4:
                s3_hi = x[..., 384:512]
                x = convert_num_channels(x, enc.encoder_dim[i])
                x = x + enc.lab_g_s3s4(x.dtype) * enc.lab_br_s3_to_s4(s3_hi)
            elif i == 5:
                hi = torch.cat([x[..., 256:384], outputs[3][..., 384:512]], dim=-1)
                x = convert_num_channels(x, enc.encoder_dim[i])
                x = x + enc.lab_g_his5(x.dtype) * enc.lab_br_hi_to_s5(hi) + enc.lab_g_s0s5(x.dtype) * enc.lab_br_s0_to_s5(outputs[0])
            else:
                x = convert_num_channels(x, enc.encoder_dim[i])
            x = module(
                x,
                chunk_size=chunk_size,
                feature_mask=feature_masks[i],
                src_key_padding_mask=(None if src_key_padding_mask is None else src_key_padding_mask[..., ::ds]),
                attn_mask=attn_mask,
            )
            outputs.append(x)
        x = enc._get_full_dim_output(outputs)
        x = enc.downsample_output(x)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lengths = (x_lens + 1) // 2
        return x, lengths
    enc.forward = _enc_forward

    # 2. Post-Encoder Cross-Scale Mixer on 25Hz encoder_out (512-dim)
    enc_dim = model.joiner.encoder_proj.in_features
    dec_dim = model.joiner.decoder_proj.in_features
    hid = 384
    model.lab_mix_norm = nn.LayerNorm(enc_dim)
    model.lab_mix_dw = nn.Conv1d(enc_dim, enc_dim, kernel_size=5, padding=2, groups=enc_dim, bias=True)
    model.lab_mix_in = nn.Linear(enc_dim, hid * 2, bias=True)
    model.lab_mix_out = nn.Linear(hid, enc_dim, bias=False)
    nn.init.normal_(model.lab_mix_dw.weight, 0.0, 0.05); nn.init.zeros_(model.lab_mix_dw.bias)
    nn.init.normal_(model.lab_mix_in.weight, 0.0, 0.05); nn.init.zeros_(model.lab_mix_in.bias)
    nn.init.normal_(model.lab_mix_out.weight, 0.0, 0.05)
    for m in (model.lab_mix_norm, model.lab_mix_dw, model.lab_mix_in, model.lab_mix_out):
        m.lr_scale = lr_scale
    model.lab_g_mix = _Gate(0.0, (1,), lr_scale=gate_lr_scale)

    orig_fwd_enc = model.forward_encoder
    def _fwd_enc(x, x_lens):
        out, out_lens = orig_fwd_enc(x, x_lens)
        h = model.lab_mix_norm(out)
        ht = h.transpose(1, 2)
        if getattr(model.encoder, "_lab_last_cs", -1) > 0:
            w_c = model.lab_mix_dw.weight[:, :, :3]
            c = F.conv1d(F.pad(ht, (2, 0)), w_c, model.lab_mix_dw.bias, groups=enc_dim)
        else:
            c = model.lab_mix_dw(ht)
        h = h + c.transpose(1, 2)
        u, v = model.lab_mix_in(h).chunk(2, dim=-1)
        out = out + model.lab_g_mix(out.dtype) * model.lab_mix_out(F.silu(u) * v)
        return out, out_lens
    model.forward_encoder = _fwd_enc

    # 3. Per-language decoder embedding (TZF4 lang_dec) with scalar gate
    model.lang_dec = nn.Embedding(n_langs, dec_dim)
    nn.init.normal_(model.lang_dec.weight, 0.0, 0.05)
    model.lang_dec.lr_scale = lr_scale
    model.lab_g_ldec = _Gate(0.0, (1,), lr_scale=gate_lr_scale)
    orig_dec_fwd = model.decoder.forward
    model.decoder._model_ref = [model]
    def _dec_fwd(*a, **kw):
        y = orig_dec_fwd(*a, **kw)
        m_ref = model.decoder._model_ref[0]
        lid = getattr(m_ref, "_v5_lang", None)
        if lid is not None:
            y = y + m_ref.lab_g_ldec(y.dtype) * m_ref.lang_dec(lid).unsqueeze(1).to(y.dtype)
        return y
    model.decoder.forward = _dec_fwd

    mods = [
        enc.lab_br_s3_to_s4, enc.lab_br_hi_to_s5, enc.lab_br_s0_to_s5,
        enc.lab_g_s3s4, enc.lab_g_his5, enc.lab_g_s0s5,
        model.lab_mix_norm, model.lab_mix_dw, model.lab_mix_in, model.lab_mix_out, model.lab_g_mix,
        model.lang_dec, model.lab_g_ldec,
    ]
    return sum(p.numel() for m in mods for p in m.parameters())
