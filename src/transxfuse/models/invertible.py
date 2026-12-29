"""Invertible baselines, re-implemented from the published descriptions (the official
repositories carry no licence, so no code is copied):

* HiNet  — Jing et al., "HiNet: Deep Image Hiding by Invertible Network", ICCV 2021.
  Haar DWT of cover and secret, 16 affine coupling blocks whose sub-networks are
  5-layer dense blocks (growth 32, last layer zero-initialised), clamp 2.0, IWT of the
  first 12 output channels gives the stego; the reveal pass runs the blocks in reverse
  on [DWT(stego'), z], z ~ N(0, I).
* DeepMIH-style — Guan et al., "DeepMIH: Deep Invertible Network for Multiple Image
  Hiding", TPAMI 2022. One HiNet-style invertible stage per secret; stage k > 1 hides
  secret k in stego_{k-1}, with an importance map I_k = IM(cover, secret_{k-1}, stego_{k-1})
  appended to the host branch; reveal runs the stages last-to-first.

Both follow the shared model interface: ``hide(cover, secrets) -> (stego, aux)`` and
``reveal(stego) -> secrets``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn


def dwt(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Haar analysis, (B, C, H, W) -> (B, 4C, H/2, W/2) as [LL, HL, LH, HH]."""
    x01, x02 = x[:, :, 0::2, :] / 2, x[:, :, 1::2, :] / 2
    x1, x2 = x01[:, :, :, 0::2], x02[:, :, :, 0::2]
    x3, x4 = x01[:, :, :, 1::2], x02[:, :, :, 1::2]
    return torch.cat((x1 + x2 + x3 + x4, -x1 - x2 + x3 + x4, -x1 + x2 - x3 + x4, x1 - x2 - x3 + x4), 1)


def iwt(x: torch.Tensor) -> torch.Tensor:
    b, c4, h, w = x.shape
    c = c4 // 4
    ll, hl, lh, hh = (x[:, i * c:(i + 1) * c] / 2 for i in range(4))
    out = x.new_zeros(b, c, 2 * h, 2 * w)
    out[:, :, 0::2, 0::2] = ll - hl - lh + hh
    out[:, :, 1::2, 0::2] = ll - hl + lh - hh
    out[:, :, 0::2, 1::2] = ll + hl - lh - hh
    out[:, :, 1::2, 1::2] = ll + hl + lh + hh
    return out


class DenseSubnet(nn.Module):
    """5-conv dense block (growth 32), optional squeeze-excitation before the output conv."""

    def __init__(self, cin: int, cout: int, se: bool = False, growth: int = 32):
        super().__init__()
        g = growth
        self.c1 = nn.Conv2d(cin, g, 3, 1, 1)
        self.c2 = nn.Conv2d(cin + g, g, 3, 1, 1)
        self.c3 = nn.Conv2d(cin + 2 * g, g, 3, 1, 1)
        self.c4 = nn.Conv2d(cin + 3 * g, g, 3, 1, 1)
        self.conv5 = nn.Conv2d(cin + 4 * g, cout, 3, 1, 1)
        self.act = nn.LeakyReLU(inplace=False)
        c_all = cin + 4 * g
        self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c_all, max(1, c_all // 16), 1, bias=False),
                                nn.ReLU(), nn.Conv2d(max(1, c_all // 16), c_all, 1, bias=False),
                                nn.Sigmoid()) if se else None

    def forward(self, x):
        x1 = self.act(self.c1(x))
        x2 = self.act(self.c2(torch.cat((x, x1), 1)))
        x3 = self.act(self.c3(torch.cat((x, x1, x2), 1)))
        x4 = self.act(self.c4(torch.cat((x, x1, x2, x3), 1)))
        h = torch.cat((x, x1, x2, x3, x4), 1)
        if self.se is not None:
            h = h * self.se(h)
        return self.conv5(h)


class AffineCoupling(nn.Module):
    """y1 = x1 + phi(x2);  y2 = x2 * exp(clamp * 2 * (sigmoid(rho(y1)) - 0.5)) + eta(y1)."""

    def __init__(self, c1: int, c2: int, clamp: float = 2.0, se: bool = False):
        super().__init__()
        self.c1, self.c2, self.clamp = c1, c2, clamp
        self.rho = DenseSubnet(c1, c2, se)
        self.eta = DenseSubnet(c1, c2, se)
        self.phi = DenseSubnet(c2, c1, se)

    def _e(self, s):
        return torch.exp(self.clamp * 2 * (torch.sigmoid(s) - 0.5))

    def forward(self, x, rev: bool = False):
        x1, x2 = x[:, :self.c1], x[:, self.c1:self.c1 + self.c2]
        if not rev:
            y1 = x1 + self.phi(x2)
            y2 = self._e(self.rho(y1)) * x2 + self.eta(y1)
        else:
            y2 = (x2 - self.eta(x1)) / self._e(self.rho(x1))
            y1 = x1 - self.phi(y2)
        return torch.cat((y1, y2), 1)


class INNStage(nn.Module):
    def __init__(self, host_ch: int, secret_ch: int = 12, blocks: int = 16, clamp: float = 2.0, se: bool = False):
        super().__init__()
        self.blocks = nn.ModuleList([AffineCoupling(host_ch, secret_ch, clamp, se) for _ in range(blocks)])

    def forward(self, x, rev: bool = False):
        for b in (reversed(self.blocks) if rev else self.blocks):
            x = b(x, rev=rev)
        return x


def init_inn(module: nn.Module, scale: float = 0.01) -> None:
    """HiNet initialisation: N(0, scale^2) everywhere, output conv of each subnet zero."""
    for name, p in module.named_parameters():
        if not p.requires_grad:
            continue
        with torch.no_grad():
            if ".conv5." in f".{name}":
                p.zero_()
            else:
                p.copy_(scale * torch.randn_like(p))


@dataclass
class HiNetConfig:
    n_secrets: int = 1
    blocks: int = 16
    clamp: float = 2.0
    init_scale: float = 0.01


class HiNet(nn.Module):
    name = "hinet"

    def __init__(self, cfg: HiNetConfig):
        super().__init__()
        if cfg.n_secrets != 1:
            raise ValueError("HiNet hides a single secret; use DeepMIH-style for N > 1")
        self.cfg, self.n_secrets = cfg, 1
        self.inn = INNStage(12, 12, cfg.blocks, cfg.clamp)
        init_inn(self, cfg.init_scale)

    def hide(self, cover, secrets):
        out = self.inn(torch.cat((dwt(cover), dwt(secrets)), 1))
        stego_dwt = out[:, :12]
        return iwt(stego_dwt), {"stego_dwt": [stego_dwt], "z": [out[:, 12:]]}

    def reveal(self, stego):
        s = dwt(stego)
        z = torch.randn_like(s)
        out = self.inn(torch.cat((s, z), 1), rev=True)
        return iwt(out[:, 12:24])


@dataclass
class DeepMIHConfig:
    n_secrets: int = 2
    blocks: int = 16
    clamp: float = 2.0
    init_scale: float = 0.01
    importance_map: bool = True


class ImportanceMap(nn.Module):
    """IM(cover, previous secret, previous stego) -> 3-channel map, trained towards cover - stego."""

    def __init__(self):
        super().__init__()
        self.net = DenseSubnet(9, 3, se=True)

    def forward(self, cover, secret, stego):
        return self.net(torch.cat((cover, secret, stego), 1) * 2.0 - 1.0)


class DeepMIHStyle(nn.Module):
    name = "deepmih"

    def __init__(self, cfg: DeepMIHConfig):
        super().__init__()
        self.cfg, self.n_secrets = cfg, cfg.n_secrets
        self.stages = nn.ModuleList()
        self.imps = nn.ModuleList()
        for k in range(cfg.n_secrets):
            host = 12 if (k == 0 or not cfg.importance_map) else 24
            self.stages.append(INNStage(host, 12, cfg.blocks, cfg.clamp, se=(k > 0)))
            if k > 0 and cfg.importance_map:
                self.imps.append(ImportanceMap())
        for st in self.stages:
            init_inn(st, cfg.init_scale)

    def hide(self, cover, secrets):
        n = self.n_secrets
        sec = [secrets[:, 3 * k:3 * k + 3] for k in range(n)]
        stego = cover
        aux = {"stegos": [], "stego_dwt": [], "imp": [], "imp_target": []}
        for k in range(n):
            host = dwt(stego)
            if k > 0 and self.cfg.importance_map:
                imp = self.imps[k - 1](cover, sec[k - 1], stego)
                aux["imp"].append(imp)
                aux["imp_target"].append(cover - stego)
                host = torch.cat((host, dwt(imp)), 1)
            out = self.stages[k](torch.cat((host, dwt(sec[k])), 1))
            sd = out[:, :12]
            stego = iwt(sd)
            aux["stegos"].append(stego)
            aux["stego_dwt"].append(sd)
        return stego, aux

    def reveal(self, stego):
        n = self.n_secrets
        rec: List[torch.Tensor] = [None] * n  # type: ignore[list-item]
        cur = dwt(stego)
        for k in range(n - 1, -1, -1):
            host = 12 if (k == 0 or not self.cfg.importance_map) else 24
            z = torch.randn(cur.shape[0], host, cur.shape[2], cur.shape[3], device=cur.device, dtype=cur.dtype)
            out = self.stages[k](torch.cat((cur, z), 1), rev=True)
            rec[k] = iwt(out[:, host:host + 12])
            cur = out[:, :12]
        return torch.cat(rec, 1)
