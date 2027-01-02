"""Token-and-Duration Transducer loss (Xu et al. 2023, arXiv 2304.06795), pure PyTorch (2026-11-15).

Same definition as NeMo's TDTLossNumba: from state (t, u) a token y[u] moves to (t + d, u + 1) for any duration d,
a blank moves to (t + d, u) for d > 0, and the utterance ends with a blank that lands exactly on t = T.
Token/blank log-probs come from a log-softmax over the label logits minus sigma (logit under-normalization);
duration log-probs from a log-softmax over the duration logits.

The alpha recursion runs over frames with all (utterance, label position) states at once; the d = 0 token moves inside
a frame are a linear recurrence over u, solved with logcumsumexp. It runs in float64 (cheap: B x U per frame).
tdt_joint_loss() computes the joiner per chunk of utterances (gradients taken per chunk at once), over each
utterance's allowed vocabulary only, so the full (B, T, U, V) logits are never held at once."""
import torch

NEG = -1.0e30


def tdt_loss(logits, dur_logits, labels, t_lens, u_lens, blank, durations, sigma=0.0):
    """logits (B, T, U+1, V), dur_logits (B, T, U+1, D), labels (B, U) int64, t_lens/u_lens (B,).
    Returns the per-utterance negative log-likelihood (B,) in float32."""
    B, T, U1, V = logits.shape
    U = U1 - 1
    durations = list(durations)
    assert durations[0] == 0 and durations[1] == 1 and durations == sorted(durations), durations
    lse = torch.logsumexp(logits.float(), dim=-1)  # (B, T, U+1)
    blk = (logits[..., blank].float() - lse - sigma).double()
    lab = labels.clamp(min=0)
    if U > 0:
        tok = (torch.gather(logits[:, :, :U, :], 3, lab[:, None, :, None].expand(B, T, U, 1)).squeeze(3).float()
               - lse[:, :, :U] - sigma).double()  # tok[b, t, u] = log P(y[u] | t, u)
    else:
        tok = blk.new_zeros(B, T, 0)
    dlp = torch.log_softmax(dur_logits.float(), dim=-1).double()  # (B, T, U+1, D)
    neg = blk.new_full((B, 1), NEG)
    alphas = []  # alphas[t]: (B, U+1)
    for t in range(T):
        parts = []
        if t == 0:
            start = blk.new_full((B, U1), NEG)
            start[:, 0] = 0.0
            parts.append(start)
        for i, d in enumerate(durations):
            if d == 0 or t - d < 0:
                continue
            a = alphas[t - d]
            parts.append(a + blk[:, t - d] + dlp[:, t - d, :, i])  # blank, stays at u
            if U > 0:  # token y[u-1] from (t - d, u - 1) to (t, u)
                parts.append(torch.cat([neg, a[:, :U] + tok[:, t - d] + dlp[:, t - d, :U, i]], 1))
        rest = torch.logsumexp(torch.stack(parts), 0) if len(parts) > 1 else parts[0]
        if U > 0:  # within-frame token moves (d = 0): alpha[u] = logaddexp(rest[u], alpha[u-1] + w[u])
            w = tok[:, t] + dlp[:, t, :U, 0]  # (B, U): weight of the move u -> u + 1 at frame t
            C = torch.cat([blk.new_zeros(B, 1), torch.cumsum(w, 1)], 1)  # C[u] = sum of w[0..u-1]
            alpha = C + torch.logcumsumexp(rest - C, 1)
        else:
            alpha = rest
        alphas.append(alpha)
    A = torch.stack(alphas, 1)  # (B, T, U+1)
    ub = u_lens.long()
    fin = []
    for i, d in enumerate(durations):
        if d == 0:
            continue
        tt = t_lens.long() - d
        ok = tt >= 0
        tc = tt.clamp(min=0)
        bi = torch.arange(B, device=A.device)
        v = A[bi, tc, ub] + blk[bi, tc, ub] + dlp[bi, tc, ub, i]
        fin.append(torch.where(ok, v, torch.full_like(v, NEG)))
    return (-torch.logsumexp(torch.stack(fin), 0)).float()


_NUMBA = {}


def numba_tdt():
    """NeMo's TDT CUDA kernel (vendored in tdt/nemo_tdt, numba + numba-cuda borrowed from the NeMo venv); verified
    equal to tdt_loss() by test_numba.py. None if it cannot load (then the PyTorch recursion is used)."""
    if "f" not in _NUMBA:
        try:
            import os, sys
            import numpy as _np
            if not hasattr(_np, "row_stack"):
                _np.row_stack = _np.vstack  # numba 0.68 still references it; numpy 2.5 removed it
            _tdt_dir = os.path.dirname(os.path.abspath(__file__))
            if _tdt_dir not in sys.path:
                sys.path.insert(0, _tdt_dir)
            from nemo_tdt.rnnt_pytorch import TDTLossNumba
            _NUMBA["f"] = TDTLossNumba
        except Exception as e:  # noqa
            import logging
            logging.warning(f"TDT numba kernel unavailable ({e!r}); using the PyTorch recursion")
            _NUMBA["f"] = None
    return _NUMBA["f"]


def _chunk_loss(enc_p, dec_p, W, b, dW, db, labels, t_lens, u_lens, blank, durations, sigma):
    """enc_p (b, T, J) / dec_p (b, U+1, J): joiner input projections; W (b, Vs, J), b (b, Vs): each utterance's own
    output rows; dW (D, J), db (D,): duration head. Returns the summed loss of the chunk."""
    h = torch.tanh(enc_p[:, :, None, :] + dec_p[:, None, :, :])  # (b, T, U+1, J)
    logits = torch.einsum("btuj,bvj->btuv", h, W.to(h.dtype)).float() + b[:, None, None, :].float()
    dur = torch.nn.functional.linear(h, dW.to(h.dtype), db.to(h.dtype)).float()
    L = numba_tdt() if logits.is_cuda else None
    if L is not None:
        acts = torch.cat([logits, dur], -1)
        del logits, dur
        return L(blank=blank, durations=list(durations), reduction="none", sigma=sigma)(
            acts, labels.long(), t_lens.long(), u_lens.long()).sum()
    return tdt_loss(logits, dur, labels, t_lens, u_lens, blank, durations, sigma).sum()


def tdt_joint_loss(joiner, encoder_out, enc_lens, decoder_out, labels, u_lens, allowed, blank, durations, sigma=0.0,
                   budget=6.0e8):
    """Summed TDT loss over the batch.
    joiner: has encoder_proj, decoder_proj, output_linear (vocab rows), duration_linear.
    encoder_out (B, T, C), decoder_out (B, U+1, C) (decoder over [blank] + labels), labels (B, U) padded,
    allowed (B, V) bool: tokens each utterance may emit (the language mask); label tokens are always added.
    budget: max elements of the (b, T, U+1, Vs) logits per chunk."""
    B, T, _ = encoder_out.shape
    U = labels.shape[1]
    dev = encoder_out.device
    enc_lens, u_lens, labels = enc_lens.to(dev).long(), u_lens.to(dev).long(), labels.to(dev).long()
    enc_p = joiner.encoder_proj(encoder_out)
    dec_p = joiner.decoder_proj(decoder_out)
    W_all, b_all = joiner.output_linear.weight, joiner.output_linear.bias  # weight: fake-quantized when QAT is on
    dW, db = joiner.duration_linear.weight, joiner.duration_linear.bias
    allowed = allowed.clone()
    pos = torch.arange(U, device=dev)[None, :] < u_lens[:, None]
    allowed.scatter_(1, torch.where(pos, labels, torch.full_like(labels, blank)), True)
    allowed[:, blank] = True
    # utterances of similar size in one chunk (the bucketing sampler already groups by duration)
    order = torch.argsort(enc_lens * (U + 1) + u_lens, descending=True).tolist()
    tl_c, ul_c, vc_c = enc_lens.tolist(), u_lens.tolist(), allowed.sum(1).tolist()  # one sync, chunking on the host
    plan = []
    i = 0
    while i < B:
        j, tm, um, vm = i, 0, 0, 0
        while j < B:
            o = order[j]
            tm2, um2, vm2 = max(tm, tl_c[o]), max(um, ul_c[o]), max(vm, vc_c[o])
            if j > i and (j + 1 - i) * tm2 * (um2 + 1) * vm2 > budget:
                break
            tm, um, vm = tm2, um2, vm2
            j += 1
        idx = torch.tensor(order[i:j], device=dev)
        tmax, umax = int(enc_lens[idx].max()), int(u_lens[idx].max())
        al = allowed[idx]
        vmax = int(al.sum(1).max())
        # each utterance's allowed ids first (blank included), padded with blank rows masked out by the bias
        rank = torch.sort((~al).to(torch.int8), dim=1, stable=True).indices[:, :vmax]  # (b, vmax) vocab ids
        valid = torch.gather(al, 1, rank)
        nv = al.shape[1]
        inv = torch.full((len(idx), nv + 1), -1, dtype=torch.long, device=dev)  # column nv: sink for padding slots
        inv.scatter_(1, torch.where(valid, rank, torch.full_like(rank, nv)), torch.arange(vmax, device=dev).expand(len(idx), vmax))
        inv = inv[:, :nv]
        assert bool((rank[:, 0] == blank).all()), "blank must be the lowest allowed id"  # blank 0 -> new index 0
        lab = labels[idx, :umax]
        lab_m = torch.gather(inv, 1, lab.clamp(min=0))
        lpos = torch.arange(umax, device=dev)[None, :] < u_lens[idx, None]
        assert bool((lab_m[lpos] >= 0).all()), "label outside the allowed vocabulary"
        lab_m = torch.where(lpos, lab_m, torch.zeros_like(lab_m))
        plan.append((idx, tmax, umax, rank, valid, lab_m))
        i = j
    need = torch.is_grad_enabled() and any(x.requires_grad for x in (enc_p, dec_p, W_all, b_all, dW, db))
    return _JointTDT.apply(enc_p, dec_p, W_all, b_all, dW, db, (plan, enc_lens, u_lens, tuple(durations), sigma, need))


class _JointTDT(torch.autograd.Function):
    """Joiner + TDT loss chunk by chunk; each chunk's gradients w.r.t. the joiner inputs and weights are computed
    right away and accumulated, so only one chunk's logits (and the kernel's gradient buffer) exist at a time and
    nothing is recomputed in backward."""

    @staticmethod
    def forward(ctx, enc_p, dec_p, W_all, b_all, dW, db, meta):
        plan, enc_lens, u_lens, durations, sigma, need = meta
        ins = [enc_p, dec_p, W_all, b_all, dW, db]
        total = torch.zeros((), dtype=torch.float32, device=enc_p.device)
        if not need:  # validation / no_grad: the loss only
            for idx, tmax, umax, rank, valid, lab_m in plan:
                bc = torch.where(valid, b_all[rank], torch.full_like(b_all[rank], -1.0e4))
                total += _chunk_loss(enc_p[idx, :tmax], dec_p[idx, :umax + 1], W_all[rank], bc, dW, db, lab_m,
                                     enc_lens[idx], u_lens[idx], 0, durations, sigma).float()
            ctx.save_for_backward()
            return total
        acc = [torch.zeros_like(x, dtype=torch.float32) for x in ins]
        with torch.enable_grad():
            leaves = [x.detach().requires_grad_(True) for x in ins]
            ep, dp, W, bb, dw, dbb = leaves
            for idx, tmax, umax, rank, valid, lab_m in plan:
                Wc = W[rank]  # (b, vmax, J)
                bc = torch.where(valid, bb[rank], torch.full_like(bb[rank], -1.0e4))
                l = _chunk_loss(ep[idx, :tmax], dp[idx, :umax + 1], Wc, bc, dw, dbb, lab_m, enc_lens[idx], u_lens[idx],
                                0, durations, sigma)
                gs = torch.autograd.grad(l, leaves, allow_unused=True)
                for a, g in zip(acc, gs):
                    if g is not None:
                        a += g.float()
                total += l.detach().float()
        ctx.save_for_backward(*[a.to(x.dtype) for a, x in zip(acc, ins)])
        return total

    @staticmethod
    def backward(ctx, go):
        return tuple(g * go.to(g.dtype) for g in ctx.saved_tensors) + (None,)