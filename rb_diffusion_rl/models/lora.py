"""Explicit FP32 LoRA weights, frozen original layers, zero B initialization."""

import math
import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha, generator):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.in_features, self.out_features = base.in_features, base.out_features
        A = torch.empty(rank, base.in_features, dtype=torch.float32)
        A.uniform_(
            -1 / math.sqrt(base.in_features), 1 / math.sqrt(base.in_features), generator=generator
        )
        self.lora_A = nn.Parameter(A.to(base.weight.device))
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32)
        )
        base.requires_grad_(False)

    def forward(self, x):
        residual = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return self.base(x) + residual.to(x.dtype)


def add_lora(model, args):
    model.requires_grad_(False)
    rng = torch.Generator().manual_seed(args.seed)
    targets = []
    for name, module in list(model.named_modules()):
        if name.rsplit(".", 1)[-1] in args.lora_target_modules and isinstance(module, nn.Linear):
            parent_name, _, key = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, key, LoRALinear(module, args.lora_r, args.lora_alpha, rng))
            targets.append(name)

    model.eval()
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    return named, targets


def get_lora_weights(named):
    return {n: p.detach().to(device="cpu", copy=True) for n, p in named}


def load_lora_weights(named, state):
    if set(state) != set(n for n, _ in named):
        raise RuntimeError("LoRA key mismatch")
    with torch.no_grad():
        for n, p in named:
            if p.shape != state[n].shape:
                raise RuntimeError("LoRA shape mismatch")
            p.copy_(state[n].to(p))
