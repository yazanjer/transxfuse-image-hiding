"""Per-image fidelity metrics on 8-bit images (inputs are quantised before scoring)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def q8(x: torch.Tensor) -> torch.Tensor:
    return torch.round(x.detach().float().clamp(0, 1) * 255.0) / 255.0


def psnr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(B,) PSNR in dB, peak 1.0, both inputs quantised to 8 bit. Identical images -> 100 dB cap."""
    mse = (q8(a) - q8(b)).pow(2).flatten(1).mean(1)
    return 10.0 * torch.log10(1.0 / mse.clamp_min(1e-10))


def _gauss(size: int = 11, sigma: float = 1.5, device=None) -> torch.Tensor:
    x = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])


def ssim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(B,) SSIM (Wang et al. 2004; 11x11 Gaussian, sigma 1.5, K=(0.01, 0.03)), mean over RGB, valid region."""
    a, b = q8(a), q8(b)
    c = a.shape[1]
    w = _gauss(device=a.device).expand(c, 1, 11, 11)
    mu_a, mu_b = F.conv2d(a, w, groups=c), F.conv2d(b, w, groups=c)
    saa = F.conv2d(a * a, w, groups=c) - mu_a ** 2
    sbb = F.conv2d(b * b, w, groups=c) - mu_b ** 2
    sab = F.conv2d(a * b, w, groups=c) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2))
    return m.flatten(1).mean(1)


class LPIPSMetric:
    def __init__(self, device, pretrained: bool = True):
        import lpips

        self.net = lpips.LPIPS(net="alex", pretrained=pretrained, pnet_rand=not pretrained, verbose=False).to(device).eval()

    @torch.no_grad()
    def __call__(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.net(q8(a) * 2 - 1, q8(b) * 2 - 1).flatten()
