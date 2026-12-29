"""Clean, single-variable research hooks for zipformer_lab ablations."""
import math
import re
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

_PUNCT_RE = re.compile(r"[\.,\?!:;…—–\-«»\"()\[\]{}„“”‚‘’/\\|@#$%^&*_+=~`<>]+")


def strip_pnc(texts):
    out = []
    for t in texts:
        # Keep apostrophes inside words, strip punctuation & lowercase
        s = _PUNCT_RE.sub(" ", t.lower())
        s = re.sub(r"(?<!\w)\x27|\x27(?!\w)", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        out.append(s)
    return out


def apply_cmvn(feature: torch.Tensor, feature_lens: torch.Tensor, is_full: bool = True) -> torch.Tensor:
    """Zero-parameter per-bin CMVN.
    Full context: exact utterance mean/std over valid frames per mel bin.
    Streaming (causal): causal cumulative mean/std anchored by 16 prior frames (mean=-6.0, std=4.0).
    """
    x = feature.float()
    N, T, C = x.shape
    mask = (torch.arange(T, device=x.device)[None, :] < feature_lens[:, None]).unsqueeze(-1).float()
    if is_full:
        cnt = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        mu = (x * mask).sum(dim=1, keepdim=True) / cnt
        var = (((x - mu) ** 2) * mask).sum(dim=1, keepdim=True) / cnt
        y = (x - mu) / torch.sqrt(var + 1e-4)
        return (y * mask).to(feature.dtype)
    else:
        prior_n = 16.0
        prior_sum = prior_n * (-6.0)
        prior_sq = prior_n * (36.0 + 16.0)  # E[x^2] = mu^2 + var
        csum = torch.cumsum(x * mask, dim=1) + prior_sum
        csq = torch.cumsum((x ** 2) * mask, dim=1) + prior_sq
        cnt = torch.cumsum(mask, dim=1) + prior_n
        mu = csum / cnt
        var = (csq / cnt - mu ** 2).clamp(min=1e-4)
        y = (x - mu) / torch.sqrt(var + 1e-4)
        return (y * mask).to(feature.dtype)


def _newton_schulz5_batched(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Batched Newton-Schulz5 over (N, R, C) matrices sharing identical shape."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = X.size(1) > X.size(2)
    if transposed:
        X = X.transpose(1, 2)
    X = X / (X.flatten(1).norm(dim=1).view(-1, 1, 1) + eps)
    for _ in range(steps):
        A = torch.bmm(X, X.transpose(1, 2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    if transposed:
        X = X.transpose(1, 2)
    return X.to(G.dtype)


def _newton_schulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class MuonHybridOptimizer(torch.optim.Optimizer):
    """Muon on 2D encoder Linear weights + ScaledAdam on all remaining parameters.
    Exposes unified param_groups so Icefall Eden scheduler + GradScaler work seamlessly.
    """
    def __init__(self, model: nn.Module, base_lr: float, muon_lr_ratio: float = 0.45, momentum: float = 0.95):
        from optim import ScaledAdam
        from icefall.utils import get_parameter_groups_with_lrs

        muon_params = []
        muon_ids = set()
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if (name.startswith("encoder.") or name.startswith("module.encoder.")) and p.ndim == 2 and min(p.shape) >= 64:
                muon_params.append(p)
                muon_ids.add(id(p))

        all_groups = get_parameter_groups_with_lrs(model, lr=base_lr, include_names=True)
        sa_groups = []
        for g in all_groups:
            if "named_params" in g:
                keep_np = [(nm, pr) for nm, pr in g["named_params"] if id(pr) not in muon_ids]
                if keep_np:
                    ng = dict(g)
                    ng["named_params"] = keep_np
                    sa_groups.append(ng)
            else:
                keep_p = [pr for pr in g["params"] if id(pr) not in muon_ids]
                if keep_p:
                    ng = dict(g)
                    ng["params"] = keep_p
                    sa_groups.append(ng)

        self.scaled_adam = ScaledAdam(sa_groups, lr=base_lr, clipping_scale=2.0)
        self.muon_group = {
            "params": muon_params,
            "lr": base_lr * muon_lr_ratio,
            "lr_scale": muon_lr_ratio,
            "momentum": momentum,
            "is_muon": True,
        }
        self.muon_state = {}
        # Expose combined param_groups list for Eden scheduler
        self.param_groups = self.scaled_adam.param_groups + [self.muon_group]
        self.state = self.scaled_adam.state
        self.defaults = self.scaled_adam.defaults
        self._optimizer_step_pre_hooks = {}
        self._optimizer_step_post_hooks = {}

    def zero_grad(self, set_to_none: bool = True):
        self.scaled_adam.zero_grad(set_to_none=set_to_none)
        for p in self.muon_group["params"]:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()

    @torch.no_grad()
    def step(self, closure=None):
        loss = self.scaled_adam.step(closure)
        lr = self.muon_group["lr"]
        beta = self.muon_group["momentum"]
        # Group 2D encoder params by shape for batched bmm Newton-Schulz5
        by_shape = {}
        for p in self.muon_group["params"]:
            g = p.grad
            if g is None:
                continue
            st = self.muon_state.setdefault(p, {})
            if "buf" not in st:
                st["buf"] = torch.zeros_like(g)
            by_shape.setdefault(p.shape, []).append((p, g, st["buf"]))
        for shp, items in by_shape.items():
            ps = [x[0] for x in items]
            gs = [x[1] for x in items]
            bs = [x[2] for x in items]
            torch._foreach_mul_(bs, beta)
            torch._foreach_add_(bs, gs)
            n_gs = torch._foreach_add(gs, bs, alpha=beta)
            if len(items) == 1:
                g_orths = [_newton_schulz5(n_gs[0])]
            else:
                stacked = torch.stack(n_gs, dim=0)
                orth = _newton_schulz5_batched(stacked)
                g_orths = list(orth.unbind(0))
            scale = math.sqrt(max(1.0, shp[0] / float(shp[1]))) * 0.2
            torch._foreach_add_(ps, g_orths, alpha=-lr * scale)
        return loss

    def state_dict(self):
        return {"scaled_adam": self.scaled_adam.state_dict()}

    def load_state_dict(self, sd):
        if "scaled_adam" in sd:
            self.scaled_adam.load_state_dict(sd["scaled_adam"])
