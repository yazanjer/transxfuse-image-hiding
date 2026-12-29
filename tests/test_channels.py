import torch
import torch.nn.functional as F

from transxfuse.channels.diffjpeg import diff_jpeg, quality_tables, quantize_8bit, _LUMA
from transxfuse.channels.real import apply_channel


def _img(b=2, s=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = F.interpolate(torch.rand(b, 3, 8, 8, generator=g), size=s, mode="bicubic", align_corners=False)
    return ((x + 0.03 * torch.randn(b, 3, s, s, generator=g)).clamp(0, 1) * 255).round() / 255


def test_quality_tables_q50_is_standard_table():
    luma, _ = quality_tables(torch.tensor([50]))
    assert torch.equal(luma[0], _LUMA)


def test_hard_rounding_matches_libjpeg():
    x = _img()
    for q in (50, 75, 95):
        a = diff_jpeg(x, torch.full((2,), q), "hard")
        b = apply_channel(x, "jpeg", q)
        mse = ((a - b) ** 2).mean()
        assert 10 * torch.log10(1 / mse) > 38.0, q  # simulator vs Pillow/libjpeg


def test_gradients_flow_through_cubic_rounding():
    x = _img().requires_grad_(True)
    diff_jpeg(x, torch.tensor([60, 90]), "cubic").sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_quantize_8bit_forward_and_ste():
    x = torch.rand(1, 3, 8, 8, requires_grad=True)
    y = quantize_8bit(x)
    assert torch.allclose(y * 255, (y * 255).round(), atol=1e-4)
    y.sum().backward()
    assert torch.allclose(x.grad, torch.ones_like(x))
