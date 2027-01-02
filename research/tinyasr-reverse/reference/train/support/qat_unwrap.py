"""Unwrap QAT-parametrized weights (X.parametrizations.weight.original -> X.weight) to a plain state dict.
usage: qat_unwrap.py IN.pt OUT.pt"""
import sys
import torch

c = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
sd = {}
for k, v in c["model"].items():
    if ".parametrizations." in k:
        if not k.endswith(".parametrizations.weight.original"):
            continue
        k = k.replace(".parametrizations.weight.original", ".weight")
    sd[k] = v
torch.save({"model": sd, "batch_idx_train": c.get("batch_idx_train")}, sys.argv[2])
