"""Model factory. Every model exposes ``n_secrets``, ``hide(cover, secrets) -> (stego, aux)``
and ``reveal(stego) -> secrets`` so one training/evaluation loop serves all methods."""
from __future__ import annotations

from typing import Any, Dict

import torch.nn as nn

from .invertible import DeepMIHConfig, DeepMIHStyle, HiNet, HiNetConfig
from .transxfuse import TransXFuse, TransXFuseConfig


def build_model(spec: Dict[str, Any], n_secrets: int) -> nn.Module:
    kind = spec["kind"]
    params = {k: v for k, v in spec.items() if k != "kind"}
    if kind == "transxfuse":
        return TransXFuse(TransXFuseConfig(n_secrets=n_secrets, **params))
    if kind == "hinet":
        return HiNet(HiNetConfig(n_secrets=n_secrets, **params))
    if kind == "deepmih":
        return DeepMIHStyle(DeepMIHConfig(n_secrets=n_secrets, **params))
    raise ValueError(f"unknown model kind {kind!r}")


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
