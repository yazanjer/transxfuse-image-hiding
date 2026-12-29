import pytest
import torch

from transxfuse.models import build_model
from transxfuse.models.invertible import dwt, iwt

TINY = {"channels": [16, 32, 64, 128], "reveal_channels": [16, 32, 64, 128], "head_dim": 16}


@pytest.mark.parametrize("spec,n", [
    ({"kind": "transxfuse", **TINY}, 1), ({"kind": "transxfuse", **TINY}, 3),
    ({"kind": "transxfuse", **TINY, "use_swin": False}, 1), ({"kind": "transxfuse", **TINY, "use_cnn": False}, 1),
    ({"kind": "transxfuse", **TINY, "cross_attention": False}, 2), ({"kind": "transxfuse", **TINY, "gated_injection": False}, 1),
    ({"kind": "hinet", "blocks": 2}, 1), ({"kind": "deepmih", "blocks": 2}, 2), ({"kind": "deepmih", "blocks": 2}, 3)])
def test_shapes_and_backward(spec, n):
    torch.manual_seed(0)
    m = build_model(spec, n)
    c, s = torch.rand(2, 3, 64, 64), torch.rand(2, 3 * n, 64, 64)
    stego, aux = m.hide(c, s)
    rec = m.reveal(stego)
    assert stego.shape == c.shape and rec.shape == s.shape
    (stego.mean() + rec.mean()).backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_transxfuse_starts_as_identity_on_cover():
    m = build_model({"kind": "transxfuse", **TINY}, 1)
    c = torch.rand(1, 3, 64, 64)
    stego, _ = m.hide(c, torch.rand(1, 3, 64, 64))
    assert torch.equal(stego, c)  # zero-initialised residual head


def test_haar_is_orthonormal_and_invertible():
    x = torch.rand(2, 3, 32, 32, dtype=torch.float64)
    y = dwt(x)
    assert torch.allclose(iwt(y), x)
    assert torch.allclose((y ** 2).sum(), (x ** 2).sum())


def test_hinet_is_exactly_invertible_given_z():
    torch.manual_seed(0)
    m = build_model({"kind": "hinet", "blocks": 3, "init_scale": 0.1}, 1).double()
    c, s = torch.rand(1, 3, 32, 32, dtype=torch.float64), torch.rand(1, 3, 32, 32, dtype=torch.float64)
    out = m.inn(torch.cat((dwt(c), dwt(s)), 1))
    back = m.inn(out, rev=True)
    assert torch.allclose(iwt(back[:, 12:24]), s, atol=1e-9)
