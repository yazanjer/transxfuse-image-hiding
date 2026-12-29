"""Training objectives.

Every method sees the same two channel paths per step (the matched degradation recipe):
  clean : stego -> 8-bit quantisation (STE)            -> reveal
  jpeg  : stego -> differentiable JPEG, Q ~ U[q_lo, q_hi] -> reveal
Secret-recovery terms are averaged over the two paths with weight 1/2 each.

TransXFuse (proposal Sec. 3.2):
  L = l1(S, C) + w_lp LPIPS(S, C) + w_ms (1 - MS-SSIM(S, C)) + w_inf mean_b ||S - C||_inf
    + w_rec * 1/2 sum_{path} mean_k [ l1(R_k, S_k) + w_lp LPIPS(R_k, S_k) ]
    + w_drift l1(R^jpeg, R^clean)
HiNet / DeepMIH-style: the authors' objectives (guide MSE, reconstruction MSE,
low-frequency wavelet MSE; DeepMIH adds importance-map MSE), sum-reduced per sample.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models.invertible import dwt


class LPIPSLoss(nn.Module):
    """LPIPS (AlexNet, v0.1) on [0, 1] inputs; frozen. ``pretrained=False`` only for CPU tests."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        import lpips  # imported lazily: it downloads AlexNet weights on first use

        self.net = lpips.LPIPS(net="alex", pretrained=pretrained, pnet_rand=not pretrained, verbose=False)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.net.eval()

    def forward(self, a, b):
        return self.net(a.float() * 2 - 1, b.float() * 2 - 1).mean()


def ms_ssim_loss(a, b):
    """1 - MS-SSIM (5 scales, standard weights). Crops of 160 px or less cannot be
    downsampled four times, so they fall back to single-scale SSIM (used by the CPU tests only;
    every configured run trains at 256 px)."""
    from pytorch_msssim import ms_ssim, ssim

    if min(a.shape[-2:]) <= 160:
        return 1 - ssim(a.float(), b.float(), data_range=1.0, win_size=7)
    return 1 - ms_ssim(a.float(), b.float(), data_range=1.0)


def linf(r: torch.Tensor) -> torch.Tensor:
    return r.abs().flatten(1).amax(dim=1).mean()


def _split(x: torch.Tensor, n: int):
    return [x[:, 3 * k:3 * k + 3] for k in range(n)]


class TransXFuseLoss(nn.Module):
    """``cover_scale`` = a in [0, 1] is set by the training loop from the warm-up curriculum
    (train.curriculum); the loss is (1 - a) * warm + a * full, where ``warm`` is MSE on cover
    and secrets and ``full`` is the proposal objective. The proposal's cover terms (l1, l-inf,
    MS-SSIM) pull towards r = 0 with a gradient that does not vanish there; from the
    zero-initialised residual they keep the network at the trivial no-hiding solution, and the
    reveal network collapses to the mean image (lr pilot and CPU reproduction, 25 Sep 2026)."""

    def __init__(self, w: Dict[str, float], lpips_pretrained: bool = True):
        super().__init__()
        self.w = w
        self.cover_scale = 1.0
        self.lp = LPIPSLoss(lpips_pretrained) if w.get("lpips", 0) > 0 else None

    def _lp(self, a, b):
        return self.lp(a, b) if self.lp is not None else a.new_zeros(())

    def forward(self, cover, secrets, stego, aux, rec: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        w, n = self.w, secrets.shape[1] // 3
        terms = {
            "c_l1": F.l1_loss(stego, cover),
            "c_lp": self._lp(stego, cover),
            "c_ms": ms_ssim_loss(stego.clamp(0, 1), cover) if w.get("msssim", 0) > 0 else cover.new_zeros(()),
            "c_inf": linf(stego - cover),
            "c_mse": F.mse_loss(stego, cover),
        }
        rec_terms = []
        for path, r in rec.items():
            per = [F.l1_loss(rk, sk) + w.get("lpips", 0) * self._lp(rk.clamp(0, 1), sk)
                   for rk, sk in zip(_split(r, n), _split(secrets, n))]
            val = torch.stack(per).mean()
            terms[f"s_{path}"] = val
            rec_terms.append(val)
        terms["s_rec"] = torch.stack(rec_terms).mean()
        terms["drift"] = F.l1_loss(rec["jpeg"], rec["clean"]) if ("jpeg" in rec and "clean" in rec) else cover.new_zeros(())
        cover = (terms["c_l1"] + w.get("lpips", 0) * terms["c_lp"] + w.get("msssim", 0) * terms["c_ms"]
                 + w.get("linf", 0) * terms["c_inf"])
        full = cover + w.get("rec", 1.0) * terms["s_rec"] + w.get("drift", 0) * terms["drift"]
        # warm-up objective (quadratic on both sides, no dead zone at r = 0), blended into the
        # proposal objective by cover_scale (set from train.curriculum)
        warm = w.get("warm_cover", 1.0) * terms["c_mse"] + torch.stack(
            [F.mse_loss(r, secrets) for r in rec.values()]).mean()
        a = self.cover_scale
        total = a * full + (1.0 - a) * warm if a < 1.0 else full
        terms["total"] = total
        return terms


def _sse(a, b):
    """Sum of squared errors per sample, averaged over the batch (authors' size_average=False / B)."""
    return (a - b).pow(2).flatten(1).sum(1).mean()


class InvertibleLoss(nn.Module):
    """HiNet (lam_rec=5, lam_guide=1, lam_low=1) and DeepMIH-style (2, 1, 1, + importance map 1)."""

    def __init__(self, w: Dict[str, float]):
        super().__init__()
        self.w = w

    def forward(self, cover, secrets, stego, aux, rec: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        w, n = self.w, secrets.shape[1] // 3
        cover_low = dwt(cover)[:, :3]
        stegos = aux.get("stegos") or [stego]
        terms = {
            "guide": torch.stack([_sse(s, cover) for s in stegos]).sum(),
            "low": torch.stack([_sse(sd[:, :3], cover_low) for sd in aux["stego_dwt"]]).sum(),
            "imp": (torch.stack([_sse(i, t) for i, t in zip(aux["imp"], aux["imp_target"])]).sum()
                    if aux.get("imp") else cover.new_zeros(())),
        }
        rec_terms = []
        for path, r in rec.items():
            val = torch.stack([_sse(rk, sk) for rk, sk in zip(_split(r, n), _split(secrets, n))]).sum()
            terms[f"s_{path}"] = val
            rec_terms.append(val)
        terms["s_rec"] = torch.stack(rec_terms).mean()
        terms["total"] = (w.get("rec", 5.0) * terms["s_rec"] + w.get("guide", 1.0) * terms["guide"]
                          + w.get("low", 1.0) * terms["low"] + w.get("imp", 1.0) * terms["imp"])
        return terms


def build_loss(model_kind: str, weights: Dict[str, float], lpips_pretrained: bool = True) -> nn.Module:
    if model_kind == "transxfuse":
        return TransXFuseLoss(weights, lpips_pretrained)
    return InvertibleLoss(weights)
