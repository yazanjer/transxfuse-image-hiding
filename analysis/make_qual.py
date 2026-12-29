"""Qualitative figures from the tiles produced by scripts/figures_infer.py (branch r/figures),
copied to analysis/figures_raw/. Writes paper/figs/fig_qualitative.* and fig_attention.*."""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import make_figs  # noqa: E402,F401  (fonts, rcParams, save)
from make_figs import DOUBLE, SINGLE, save  # noqa: E402

RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures_raw")
META = json.load(open(os.path.join(RAW, "meta.json")))
RUNS = [("e1_txf_n1-s0", "TransXFuse"), ("e1_hinet_n1-s0", "HiNet")]


def img(g, name):
    return np.asarray(Image.open(os.path.join(RAW, f"g{g}", name)))


def fig_qualitative():
    groups = META["groups"]
    cols = 2 + 4 * len(RUNS)
    fig, axes = plt.subplots(len(groups), cols, figsize=(DOUBLE, DOUBLE / cols * len(groups) * 1.22))
    heads = ["Cover", "Secret"]
    for _, name in RUNS:
        heads += [f"{name}\nstego", f"{name}\n$|C'-C|\\times10$", f"{name}\nrecovered", f"{name}\n$|\\hat S-S|\\times4$"]
    for r, g in enumerate(groups):
        tiles = [img(g, "cover.webp"), img(g, "secret1.webp")]
        caps = ["", ""]
        for run, _ in RUNS:
            t = META["runs"][run]["tiles"]
            tiles += [img(g, f"{run}_stego.webp"), img(g, f"{run}_dstego.webp"),
                      img(g, f"{run}_rec1.webp"), img(g, f"{run}_drec1.webp")]
            caps += [f"{t[f'g{g}_stego_psnr']:.2f} dB", "", f"{t[f'g{g}_rec1_psnr']:.2f} dB", ""]
        for c, (tile, cap) in enumerate(zip(tiles, caps)):
            ax = axes[r, c]
            ax.imshow(tile, cmap="gray" if tile.ndim == 2 else None, vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.3)
            if r == 0:
                ax.set_title(heads[c], fontsize=5.6, pad=2)
            if cap:
                ax.set_xlabel(cap, fontsize=5.6, labelpad=1)
        axes[r, 0].set_ylabel(f"Group {g}", fontsize=6.5)
    fig.subplots_adjust(wspace=0.04, hspace=0.18)
    save(fig, "fig_qualitative")


def fig_attention():
    grid = np.asarray(Image.open(os.path.join(RAW, "attn_g0.png")))
    keys = json.load(open(os.path.join(RAW, "attn_g0.json")))["keys"]
    maps = {k: grid[:, 64 * i:64 * (i + 1)] for i, k in enumerate(keys)}
    g = META["groups"][0]
    fig, axes = plt.subplots(2, 5, figsize=(SINGLE, SINGLE * 0.47),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1, 1]})
    cover = img(g, "cover.webp")
    for r in range(2):
        axes[r, 0].imshow(cover)
        axes[r, 0].set_xticks([])
        axes[r, 0].set_yticks([])
    axes[0, 0].set_title("Cover", fontsize=6)
    for i in range(4):
        for r, tag in enumerate(("c_from_s", "s_from_c")):
            ax = axes[r, i + 1]
            ax.imshow(maps[f"e1_txf_n1-s0|g{g}|{i}_{tag}"], cmap="magma", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                res = 256 // 2 ** i
                ax.set_title(f"Scale {i + 1} (${res}^2$)", fontsize=6)
    axes[0, 0].set_ylabel("CNN$\\leftarrow$Swin", fontsize=6)
    axes[1, 0].set_ylabel("Swin$\\leftarrow$CNN", fontsize=6)
    fig.subplots_adjust(wspace=0.05, hspace=0.08)
    save(fig, "fig_attention")


if __name__ == "__main__":
    fig_qualitative()
    fig_attention()
