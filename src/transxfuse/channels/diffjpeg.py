"""Differentiable JPEG (baseline JFIF, 4:2:0) and 8-bit quantisation.

The forward model follows libjpeg's pipeline: RGB -> YCbCr (JFIF, full range),
level shift by -128, 2x2 averaging of the chroma planes, 8x8 orthonormal DCT,
division by the IJG quality-scaled standard tables, rounding, dequantisation,
inverse DCT, chroma upsampling and YCbCr -> RGB. Rounding is replaced by a
differentiable surrogate during training:

* ``"cubic"``: round(x) + (x - round(x))**3  (Shin and Song, 2017)
* ``"ste"``:   straight-through estimator (forward = round, gradient = 1)
* ``"hard"``:  true rounding (no gradient; used to check the forward model)

The quality factor is drawn per sample, so one batch can mix qualities.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

# ITU-T T.81 Annex K standard tables
_LUMA = torch.tensor([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99]], dtype=torch.float32)
_CHROMA = torch.tensor([
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99]], dtype=torch.float32)


def _dct_matrix(n: int = 8) -> torch.Tensor:
    d = torch.zeros(n, n, dtype=torch.float64)
    for k in range(n):
        a = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
        for i in range(n):
            d[k, i] = a * math.cos(math.pi * (2 * i + 1) * k / (2 * n))
    return d.float()


_D = _dct_matrix()


def quality_tables(quality: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """IJG scaling of the standard tables; ``quality`` has shape (B,), values 1..100."""
    q = quality.float().clamp(1, 100)
    scale = torch.where(q < 50, 5000.0 / q, 200.0 - 2.0 * q)  # (B,)
    s = scale.view(-1, 1, 1)
    luma = torch.floor((_LUMA.to(q.device) * s + 50.0) / 100.0).clamp(1, 255)
    chroma = torch.floor((_CHROMA.to(q.device) * s + 50.0) / 100.0).clamp(1, 255)
    return luma, chroma  # (B, 8, 8) each


def rgb_to_ycbcr(x: torch.Tensor) -> torch.Tensor:
    """x in [0, 255]."""
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
    return torch.stack([y, cb, cr], dim=1)


def ycbcr_to_rgb(x: torch.Tensor) -> torch.Tensor:
    y, cb, cr = x[:, 0], x[:, 1] - 128.0, x[:, 2] - 128.0
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return torch.stack([r, g, b], dim=1)


def _round(x: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "hard":
        return torch.round(x)
    if mode == "ste":
        return x + (torch.round(x) - x).detach()
    if mode == "cubic":
        r = torch.round(x)
        return r + (x - r) ** 3
    raise ValueError(f"unknown rounding mode {mode!r}")


def _blockify(p: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """(B, H, W) -> (B, nb, 8, 8)."""
    b, h, w = p.shape
    blocks = p.reshape(b, h // 8, 8, w // 8, 8).permute(0, 1, 3, 2, 4).reshape(b, -1, 8, 8)
    return blocks, h, w


def _unblockify(blocks: torch.Tensor, h: int, w: int) -> torch.Tensor:
    b = blocks.shape[0]
    return blocks.reshape(b, h // 8, w // 8, 8, 8).permute(0, 1, 3, 2, 4).reshape(b, h, w)


def _jpeg_plane(p: torch.Tensor, table: torch.Tensor, mode: str) -> torch.Tensor:
    d = _D.to(p.device, p.dtype)
    blocks, h, w = _blockify(p)
    coef = d @ blocks @ d.t()
    t = table.to(p.dtype).unsqueeze(1)  # (B, 1, 8, 8)
    coef = _round(coef / t, mode) * t
    blocks = d.t() @ coef @ d
    return _unblockify(blocks, h, w)


def diff_jpeg(x: torch.Tensor, quality: torch.Tensor, mode: str = "cubic") -> torch.Tensor:
    """Differentiable JPEG round trip.

    x: (B, 3, H, W) in [0, 1], H and W multiples of 16. quality: (B,) tensor.
    Returns a tensor in [0, 1] (clamped; the clamp passes gradient inside range).
    """
    if x.shape[-1] % 16 or x.shape[-2] % 16:
        raise ValueError("diff_jpeg needs H, W divisible by 16 (4:2:0 MCUs)")
    orig_dtype = x.dtype
    x = x.float()
    luma_t, chroma_t = quality_tables(quality.to(x.device))
    ycc = rgb_to_ycbcr(x.clamp(0, 1) * 255.0) - 128.0
    y = _jpeg_plane(ycc[:, 0], luma_t, mode)
    c = F.avg_pool2d(ycc[:, 1:], 2)
    cb = _jpeg_plane(c[:, 0], chroma_t, mode)
    cr = _jpeg_plane(c[:, 1], chroma_t, mode)
    c = torch.stack([cb, cr], dim=1)
    c = F.interpolate(c, scale_factor=2, mode="bilinear", align_corners=False)
    out = ycbcr_to_rgb(torch.cat([y.unsqueeze(1), c], dim=1) + 128.0) / 255.0
    return out.clamp(0, 1).to(orig_dtype)


def quantize_8bit(x: torch.Tensor) -> torch.Tensor:
    """What a saved 8-bit PNG holds, with a straight-through gradient."""
    q = torch.round(x.clamp(0, 1) * 255.0) / 255.0
    return x + (q - x).detach()


def sample_quality(batch: int, lo: int, hi: int, generator: Optional[torch.Generator] = None,
                   device=None) -> torch.Tensor:
    q = torch.randint(lo, hi + 1, (batch,), generator=generator)
    return q.to(device) if device is not None else q
