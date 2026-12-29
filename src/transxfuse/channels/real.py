"""Real (non-differentiable) channels used at evaluation: 8-bit PNG and libjpeg via Pillow."""
from __future__ import annotations

import io

import numpy as np
import torch
from PIL import Image


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """(B, 3, H, W) float in [0, 1] -> (B, H, W, 3) uint8."""
    arr = (x.detach().float().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
    return np.ascontiguousarray(arr.transpose(0, 2, 3, 1))


def from_uint8(arr: np.ndarray, device=None) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(arr.transpose(0, 3, 1, 2))).float().div_(255.0)
    return t.to(device) if device is not None else t


def jpeg_roundtrip_uint8(img: np.ndarray, quality: int) -> tuple[np.ndarray, int]:
    """One image through Pillow's libjpeg encoder (4:2:0, baseline). Returns (decoded, bytes)."""
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=int(quality), subsampling=2, optimize=False)
    size = buf.tell()
    buf.seek(0)
    with Image.open(buf) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8), size


def apply_channel(x: torch.Tensor, channel: str, quality: int | None = None) -> torch.Tensor:
    """channel in {"png", "jpeg"}; x is the float stego image. Output is on x's device."""
    arr = to_uint8(x)
    if channel == "png":
        return from_uint8(arr, x.device)
    if channel == "jpeg":
        if quality is None:
            raise ValueError("jpeg channel needs a quality")
        out = np.stack([jpeg_roundtrip_uint8(a, quality)[0] for a in arr])
        return from_uint8(out, x.device)
    raise ValueError(f"unknown channel {channel!r}")
