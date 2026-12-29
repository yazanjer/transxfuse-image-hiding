"""TransXFuse: dual-branch (CNN + Swin) hiding network with bidirectional cross-attention
fusion, gated secret injection, a U-Net stego decoder and a U-Net reveal decoder.

Hiding network H(cover, secrets) -> stego = cover + r, for N secrets stacked on channels.
Reveal network  R(stego') -> N secrets, where stego' is the channel output.

Ablation switches (all default on): ``use_cnn``, ``use_swin``, ``cross_attention``,
``gated_injection``. With one branch disabled the fusion step is skipped and the
remaining branch's features carry the injection.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence

import torch
import torch.nn as nn

from .blocks import (BiCrossAttention, ConcatFusion, ConvBlock, Down, GatedInjection,
                     SwinBlock, Up)


@dataclass
class TransXFuseConfig:
    n_secrets: int = 1
    channels: Sequence[int] = (48, 96, 192, 384)
    cnn_blocks: Sequence[int] = (1, 1, 2, 2)
    swin_depths: Sequence[int] = (1, 1, 2, 2)  # 6 Swin layers in total
    head_dim: int = 24
    window: int = 8
    reveal_channels: Sequence[int] = (48, 96, 192, 384)
    use_cnn: bool = True
    use_swin: bool = True
    cross_attention: bool = True
    gated_injection: bool = True
    residual_bound: float = 0.0  # >0: r = b * tanh(raw / b), i.e. |r| < b (identity near zero)
    extra: dict = field(default_factory=dict)


def _swin_stage(c: int, depth: int, head_dim: int, window: int) -> nn.Sequential:
    heads = max(1, c // head_dim)
    return nn.Sequential(*[SwinBlock(c, heads, window, shift=(window // 2 if i % 2 else 0)) for i in range(depth)])


class SecretPyramid(nn.Module):
    """Multi-scale features of the stacked secrets."""

    def __init__(self, cin: int, chans: Sequence[int]):
        super().__init__()
        self.stem = nn.Conv2d(cin, chans[0], 3, 1, 1)
        self.stages = nn.ModuleList()
        prev = chans[0]
        for i, c in enumerate(chans):
            layers: List[nn.Module] = [] if i == 0 else [Down(prev, c)]
            layers.append(ConvBlock(c))
            self.stages.append(nn.Sequential(*layers))
            prev = c

    def forward(self, s: torch.Tensor) -> List[torch.Tensor]:
        x = self.stem(s)
        out = []
        for st in self.stages:
            x = st(x)
            out.append(x)
        return out


class UNetDecoder(nn.Module):
    """Decodes a 4-level feature pyramid (fine -> coarse) to ``cout`` channels."""

    def __init__(self, chans: Sequence[int], cout: int, zero_init: bool):
        super().__init__()
        self.ups = nn.ModuleList()
        self.blocks = nn.ModuleList()
        for i in range(len(chans) - 1, 0, -1):
            self.ups.append(Up(chans[i], chans[i - 1]))
            self.blocks.append(nn.Sequential(nn.Conv2d(2 * chans[i - 1], chans[i - 1], 1), ConvBlock(chans[i - 1])))
        self.out = nn.Conv2d(chans[0], cout, 3, 1, 1)
        if zero_init:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, feats: List[torch.Tensor]) -> torch.Tensor:
        x = feats[-1]
        for up, blk, skip in zip(self.ups, self.blocks, reversed(feats[:-1])):
            x = blk(torch.cat([up(x), skip], dim=1))
        return self.out(x)


class HidingNet(nn.Module):
    def __init__(self, cfg: TransXFuseConfig):
        super().__init__()
        if not (cfg.use_cnn or cfg.use_swin):
            raise ValueError("at least one branch must be enabled")
        self.cfg = cfg
        ch = list(cfg.channels)
        self.stem = nn.Conv2d(3, ch[0], 3, 1, 1)
        self.secret = SecretPyramid(3 * cfg.n_secrets, ch)
        self.cnn = nn.ModuleList() if cfg.use_cnn else None
        self.swin = nn.ModuleList() if cfg.use_swin else None
        self.cnn_down = nn.ModuleList()
        self.swin_down = nn.ModuleList()
        self.fuse = nn.ModuleList()
        self.inject = nn.ModuleList()
        for i, c in enumerate(ch):
            if cfg.use_cnn:
                self.cnn.append(nn.Sequential(*[ConvBlock(c) for _ in range(cfg.cnn_blocks[i])]))
                self.cnn_down.append(nn.Identity() if i == 0 else Down(ch[i - 1], c))
            if cfg.use_swin:
                self.swin.append(_swin_stage(c, cfg.swin_depths[i], cfg.head_dim, cfg.window))
                self.swin_down.append(nn.Identity() if i == 0 else Down(ch[i - 1], c))
            if cfg.use_cnn and cfg.use_swin:
                heads = max(1, c // cfg.head_dim)
                self.fuse.append(BiCrossAttention(c, heads, cfg.window) if cfg.cross_attention else ConcatFusion(c))
            self.inject.append(GatedInjection(c, cfg.gated_injection))
        self.decoder = UNetDecoder(ch, 3, zero_init=True)

    def forward(self, cover: torch.Tensor, secrets: torch.Tensor) -> torch.Tensor:
        """Returns the residual r; stego = cover + r."""
        x0 = self.stem(cover * 2.0 - 1.0)
        p = self.secret(secrets * 2.0 - 1.0)
        cf = sf = x0
        feats = []
        for i in range(len(self.cfg.channels)):
            if self.cnn is not None:
                cf = self.cnn[i](self.cnn_down[i](cf))
            if self.swin is not None:
                sf = self.swin[i](self.swin_down[i](sf))
            if self.cnn is not None and self.swin is not None:
                cf, sf, f = self.fuse[i](cf, sf)
            else:
                f = cf if self.cnn is not None else sf
            f = self.inject[i](f, p[i])
            # the injected map feeds the next stage of both branches
            if self.cnn is not None:
                cf = cf + f if self.swin is not None else f
            if self.swin is not None:
                sf = sf + f if self.cnn is not None else f
            feats.append(f)
        return self.decoder(feats)


class RevealNet(nn.Module):
    """Plain convolutional U-Net: stego' -> stacked secrets."""

    def __init__(self, n_secrets: int, chans: Sequence[int]):
        super().__init__()
        ch = list(chans)
        self.stem = nn.Conv2d(3, ch[0], 3, 1, 1)
        self.enc = nn.ModuleList()
        for i, c in enumerate(ch):
            layers: List[nn.Module] = [] if i == 0 else [Down(ch[i - 1], c)]
            layers += [ConvBlock(c), ConvBlock(c)]
            self.enc.append(nn.Sequential(*layers))
        self.decoder = UNetDecoder(ch, 3 * n_secrets, zero_init=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x * 2.0 - 1.0)
        feats = []
        for e in self.enc:
            h = e(h)
            feats.append(h)
        return self.decoder(feats) * 0.5 + 0.5


class TransXFuse(nn.Module):
    """Uniform interface shared with the baselines (see ``models.base``)."""

    name = "transxfuse"

    def __init__(self, cfg: TransXFuseConfig):
        super().__init__()
        self.cfg = cfg
        self.n_secrets = cfg.n_secrets
        self.hide_net = HidingNet(cfg)
        self.reveal_net = RevealNet(cfg.n_secrets, cfg.reveal_channels)

    def hide(self, cover: torch.Tensor, secrets: torch.Tensor):
        r = self.hide_net(cover, secrets)
        b = self.cfg.residual_bound
        if b > 0:
            r = b * torch.tanh(r / b)
        return cover + r, {"residual": r}

    def reveal(self, stego: torch.Tensor) -> torch.Tensor:
        return self.reveal_net(stego)
