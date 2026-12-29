import torch
from pytorch_msssim import ssim as ref_ssim

from transxfuse.metrics import psnr, ssim


def test_psnr_known_value():
    a = torch.zeros(1, 3, 16, 16)
    b = torch.full((1, 3, 16, 16), 10 / 255)
    assert abs(float(psnr(a, b)) - 10 * torch.log10(torch.tensor(255.0 ** 2 / 100)).item()) < 1e-4


def test_psnr_identical_is_capped():
    a = torch.rand(2, 3, 8, 8)
    assert torch.all(psnr(a, a) >= 99.9)


def test_ssim_matches_reference_implementation():
    torch.manual_seed(0)
    a = torch.rand(2, 3, 64, 64)
    b = (a + 0.05 * torch.randn_like(a)).clamp(0, 1)
    q = lambda x: torch.round(x * 255) / 255  # noqa: E731
    ours = ssim(a, b)
    ref = ref_ssim(q(a), q(b), data_range=1.0, size_average=False, win_size=11, win_sigma=1.5)
    assert torch.allclose(ours, ref, atol=1e-4)
    assert torch.allclose(ssim(a, a), torch.ones(2), atol=1e-6)
