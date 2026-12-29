"""Building blocks: residual conv blocks, (shifted) window self-attention, window cross-attention."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(8, c), c)


class ConvBlock(nn.Module):
    """Pre-activation residual block: GN-GELU-conv3x3-GN-GELU-conv3x3 + identity."""

    def __init__(self, c: int):
        super().__init__()
        self.body = nn.Sequential(_gn(c), nn.GELU(), nn.Conv2d(c, c, 3, 1, 1),
                                  _gn(c), nn.GELU(), nn.Conv2d(c, c, 3, 1, 1))

    def forward(self, x):
        return x + self.body(x)


class Down(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, 2, 1)

    def forward(self, x):
        return self.conv(x)


class Up(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, 1, 1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


# --------------------------------------------------------------------------- #
# Window helpers
# --------------------------------------------------------------------------- #
def _pad(x: torch.Tensor, w: int):
    _, _, h, wd = x.shape
    ph, pw = (w - h % w) % w, (w - wd % w) % w
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph))
    return x, ph, pw


def window_partition(x: torch.Tensor, w: int) -> torch.Tensor:
    """(B, C, H, W) -> (B*nW, w*w, C)."""
    b, c, h, wd = x.shape
    x = x.reshape(b, c, h // w, w, wd // w, w).permute(0, 2, 4, 3, 5, 1)
    return x.reshape(-1, w * w, c)


def window_reverse(t: torch.Tensor, w: int, b: int, c: int, h: int, wd: int) -> torch.Tensor:
    x = t.reshape(b, h // w, wd // w, w, w, c).permute(0, 5, 1, 3, 2, 4)
    return x.reshape(b, c, h, wd)


class RelPosBias(nn.Module):
    def __init__(self, window: int, heads: int):
        super().__init__()
        self.window = window
        self.table = nn.Parameter(torch.zeros((2 * window - 1) ** 2, heads))
        nn.init.trunc_normal_(self.table, std=0.02)
        coords = torch.stack(torch.meshgrid(torch.arange(window), torch.arange(window), indexing="ij")).flatten(1)
        rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0) + (window - 1)
        self.register_buffer("index", rel[..., 0] * (2 * window - 1) + rel[..., 1], persistent=False)

    def forward(self) -> torch.Tensor:
        n = self.window * self.window
        return self.table[self.index.view(-1)].view(n, n, -1).permute(2, 0, 1)  # (heads, n, n)


class WindowAttention(nn.Module):
    """Multi-head attention inside non-overlapping windows; self- or cross-attention.

    Queries come from ``x``; keys/values from ``ctx`` (defaults to ``x``). With
    ``shift`` > 0 both maps are cyclically shifted before partitioning and a
    region mask stops attention across the wrapped borders (Swin, Liu et al. 2021).
    """

    def __init__(self, c: int, heads: int, window: int = 8, shift: int = 0):
        super().__init__()
        assert c % heads == 0
        self.c, self.heads, self.window, self.shift = c, heads, window, shift
        self.q = nn.Linear(c, c)
        self.kv = nn.Linear(c, 2 * c)
        self.proj = nn.Linear(c, c)
        self.bias = RelPosBias(window, heads)

    def _mask(self, hp: int, wp: int, device) -> torch.Tensor | None:
        if not self.shift:
            return None
        w, s = self.window, self.shift
        img = torch.zeros(1, 1, hp, wp, device=device)
        cnt = 0
        for hs in (slice(0, -w), slice(-w, -s), slice(-s, None)):
            for ws in (slice(0, -w), slice(-w, -s), slice(-s, None)):
                img[:, :, hs, ws] = cnt
                cnt += 1
        win = window_partition(img, w).squeeze(-1)  # (nW, n)
        m = win.unsqueeze(1) - win.unsqueeze(2)
        return torch.zeros_like(m).masked_fill(m != 0, float("-inf"))  # (nW, n, n)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor | None = None) -> torch.Tensor:
        b, c, h, wd = x.shape
        ctx = x if ctx is None else ctx
        x, ph, pw = _pad(x, self.window)
        ctx, _, _ = _pad(ctx, self.window)
        hp, wp = x.shape[-2:]
        if self.shift:
            x = torch.roll(x, (-self.shift, -self.shift), (2, 3))
            ctx = torch.roll(ctx, (-self.shift, -self.shift), (2, 3))
        qt, kt = window_partition(x, self.window), window_partition(ctx, self.window)
        nw_total, n, _ = qt.shape
        hd = c // self.heads
        q = self.q(qt).reshape(nw_total, n, self.heads, hd).transpose(1, 2)
        k, v = self.kv(kt).chunk(2, dim=-1)
        k = k.reshape(nw_total, n, self.heads, hd).transpose(1, 2)
        v = v.reshape(nw_total, n, self.heads, hd).transpose(1, 2)
        attn_mask = self.bias().to(q.dtype).unsqueeze(0)  # (1, heads, n, n), broadcast over windows
        mask = self._mask(hp, wp, x.device)
        if mask is not None:  # windows are ordered batch-major: index = b * nW + w
            attn_mask = attn_mask + mask.to(q.dtype).repeat(b, 1, 1).unsqueeze(1)  # (b*nW, heads, n, n)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = self.proj(out.transpose(1, 2).reshape(nw_total, n, c))
        out = window_reverse(out, self.window, b, c, hp, wp)
        if self.shift:
            out = torch.roll(out, (self.shift, self.shift), (2, 3))
        return out[:, :, :h, :wd] if (ph or pw) else out


class _LN2d(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x):
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class SwinBlock(nn.Module):
    """LN - (S)W-MSA - residual - LN - MLP - residual, on (B, C, H, W) maps."""

    def __init__(self, c: int, heads: int, window: int = 8, shift: int = 0, mlp_ratio: float = 4.0):
        super().__init__()
        self.n1, self.n2 = _LN2d(c), _LN2d(c)
        self.attn = WindowAttention(c, heads, window, shift)
        hidden = int(c * mlp_ratio)
        self.mlp = nn.Sequential(nn.Conv2d(c, hidden, 1), nn.GELU(), nn.Conv2d(hidden, c, 1))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class BiCrossAttention(nn.Module):
    """Bidirectional window cross-attention between a CNN map and a Swin map (fusion Phi).

    c' = c + CA(q=c, kv=s);  s' = s + CA(q=s, kv=c);  f = conv1x1([c', s']).
    """

    def __init__(self, c: int, heads: int, window: int = 8):
        super().__init__()
        self.nc, self.ns = _LN2d(c), _LN2d(c)
        self.c_from_s = WindowAttention(c, heads, window)
        self.s_from_c = WindowAttention(c, heads, window)
        self.merge = nn.Conv2d(2 * c, c, 1)

    def forward(self, cf: torch.Tensor, sf: torch.Tensor):
        a, b = self.nc(cf), self.ns(sf)
        cf2 = cf + self.c_from_s(a, b)
        sf2 = sf + self.s_from_c(b, a)
        return cf2, sf2, self.merge(torch.cat([cf2, sf2], dim=1))


class ConcatFusion(nn.Module):
    """Ablation of Phi: no attention, features merged by a 1x1 convolution."""

    def __init__(self, c: int):
        super().__init__()
        self.merge = nn.Conv2d(2 * c, c, 1)

    def forward(self, cf, sf):
        return cf, sf, self.merge(torch.cat([cf, sf], dim=1))


class GatedInjection(nn.Module):
    """f <- f + g * P(p),  g = sigmoid(conv3x3([f, p])).  ``gated=False`` sets g = 1."""

    def __init__(self, c: int, gated: bool = True):
        super().__init__()
        self.gated = gated
        self.proj = nn.Conv2d(c, c, 1)
        if gated:
            self.gate = nn.Conv2d(2 * c, c, 3, 1, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)  # g = 0.5 at start

    def forward(self, f, p):
        inj = self.proj(p)
        if not self.gated:
            return f + inj
        return f + torch.sigmoid(self.gate(torch.cat([f, p], dim=1))) * inj
