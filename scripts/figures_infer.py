"""Qualitative material for the E-I paper (residual/error maps, cross-attention response maps).

  python scripts/figures_infer.py e1_txf_n1-s0 e1_hinet_n1-s0

Weights are read from $CKPT_DIR/<run>/best.pt (python -m transxfuse.train writes them there).
COCO test groups FIG_GROUPS (default 0,500: fixed, evenly spaced, not selected on outcome)
are embedded with each model's best checkpoint and passed through the lossless channel.

Outputs ($OUT_DIR/_figures): for every group and model, 160-px tiles
  cover.jpg, secret.jpg, <run>_stego.jpg, <run>_rec.jpg (JPEG q90),
  <run>_dstego.png = |stego - cover| (channel mean) x 10, <run>_drec.png = |rec - secret| x 4,
plus attn.npz: for TransXFuse runs, the L2 norm over channels of each cross-attention update
(CNN<-Swin and Swin<-CNN) at every fusion stage, resampled to 64 x 64, uint8 per map with the
per-map maxima stored in ``scale``; and meta.json (steps, per-tile PSNR, gains).
"""
from __future__ import annotations

import io
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from transxfuse.channels.real import apply_channel  # noqa: E402
from transxfuse.data import EvalSet, read_split  # noqa: E402
from transxfuse.metrics import psnr  # noqa: E402
from transxfuse.models import build_model  # noqa: E402
from transxfuse.utils import config_hash, load_config, log, push_dir, save_json  # noqa: E402


TILE = 160
G_STEGO, G_REC = 10.0, 4.0


def _u8(x: torch.Tensor) -> np.ndarray:  # (3,H,W) in [0,1] -> HWC uint8
    return (x.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)


def _save_rgb(path, x):
    Image.fromarray(_u8(x)).resize((TILE, TILE), Image.BICUBIC).save(path, quality=90)


def _save_gray(path, d, gain):
    a = (d.mean(0).mul(gain).clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(a).resize((TILE, TILE), Image.BILINEAR).save(path, optimize=True)


def fetch_weights(run: str, dest: str) -> str:
    """Best checkpoint of a run: $CKPT_DIR/<run>/best.pt or <dest>/<run>_best.pt."""
    for p in (os.path.join(os.environ.get("CKPT_DIR", "ckpt"), run, "best.pt"), os.path.join(dest, f"{run}_best.pt")):
        if os.path.exists(p):
            return p
    raise SystemExit(f"{run}: checkpoint not found")


def main(runs):
    work = os.environ.get("WORK", "/workspace")
    data_dir = os.environ.get("DATA_DIR", os.path.join(work, "data"))
    out = os.path.join(os.environ.get("OUT_DIR", os.path.join(work, "out")), "_figures")
    wdir = os.path.join(work, "fig_weights")
    os.makedirs(out, exist_ok=True)
    os.makedirs(wdir, exist_ok=True)
    groups = [int(g) for g in os.environ.get("FIG_GROUPS", "0,500").split(",")]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = {"groups": groups, "tile": TILE, "gain_stego": G_STEGO, "gain_rec": G_REC, "runs": {}}
    attn, scale = {}, {}
    es = None
    for run in runs:
        cfg_name, _, seed = run.rpartition("-s")
        cfg = load_config(os.path.join(ROOT, "configs", f"{cfg_name}.yaml"), [f"seed={seed}"])
        n = int(cfg["n_secrets"])
        if es is None:
            es = EvalSet("coco", read_split(data_dir, "coco"), cfg["train"]["size"], cfg["eval"].get("coco_groups"),
                         os.path.join(data_dir, "cache"))
        st = torch.load(fetch_weights(run, wdir), map_location=device, weights_only=False)
        if st.get("config_hash") != config_hash(cfg):
            raise SystemExit(f"{run}: config hash mismatch")
        model = build_model(cfg["model"], n).to(device).eval()
        model.load_state_dict(st["model"])
        meta["runs"][run] = {"step": st.get("step"), "n_secrets": n, "tiles": {}}
        hooks, cur = [], {}
        hn = getattr(model, "hide_net", None)
        if hn is not None and len(getattr(hn, "fuse", [])) and hasattr(hn.fuse[0], "c_from_s"):
            for i, fu in enumerate(hn.fuse):
                for tag, mod in (("c_from_s", fu.c_from_s), ("s_from_c", fu.s_from_c)):
                    hooks.append(mod.register_forward_hook(
                        lambda m, a, o, k=f"{i}_{tag}": cur.__setitem__(k, o.detach().float())))
        for g in groups:
            idx = es.groups[g]
            cov = torch.from_numpy(es.images[idx[0]].transpose(2, 0, 1).copy()).float().div(255).unsqueeze(0).to(device)
            sec = torch.from_numpy(np.concatenate([es.images[i] for i in idx[1:1 + n]], -1).transpose(2, 0, 1).copy()
                                   ).float().div(255).unsqueeze(0).to(device)
            with torch.no_grad():
                cur.clear()
                stego, _ = model.hide(cov, sec)
                s8 = apply_channel(stego.float(), "png")
                rec = model.reveal(s8).float()
            gd = os.path.join(out, f"g{g}")
            os.makedirs(gd, exist_ok=True)
            _save_rgb(os.path.join(gd, "cover.jpg"), cov[0])
            for k in range(n):
                sk = sec[0, 3 * k:3 * k + 3]
                if not os.path.exists(os.path.join(gd, f"secret{k + 1}.jpg")):
                    _save_rgb(os.path.join(gd, f"secret{k + 1}.jpg"), sk)
                rk = rec[0, 3 * k:3 * k + 3]
                _save_rgb(os.path.join(gd, f"{run}_rec{k + 1}.jpg"), rk)
                _save_gray(os.path.join(gd, f"{run}_drec{k + 1}.png"), (rk - sk).abs(), G_REC)
                meta["runs"][run]["tiles"][f"g{g}_rec{k + 1}_psnr"] = float(psnr(rk[None], sk[None])[0])
            _save_rgb(os.path.join(gd, f"{run}_stego.jpg"), s8[0])
            _save_gray(os.path.join(gd, f"{run}_dstego.png"), (s8[0] - cov[0]).abs(), G_STEGO)
            meta["runs"][run]["tiles"][f"g{g}_stego_psnr"] = float(psnr(s8, cov)[0])
            for k, v in cur.items():
                m = F.interpolate(v.norm(dim=1, keepdim=True), size=(64, 64), mode="area")[0, 0]
                mx = float(m.max())
                key = f"{run}|g{g}|{k}"
                attn[key] = (m / max(mx, 1e-8) * 255 + 0.5).clamp(0, 255).byte().cpu().numpy()
                scale[key] = mx
        for h in hooks:
            h.remove()
    if attn:
        keys = sorted(attn)
        np.savez_compressed(os.path.join(out, "attn.npz"), keys=np.array(keys),
                            maps=np.stack([attn[k] for k in keys]), scale=np.array([scale[k] for k in keys]))
    save_json(os.path.join(out, "meta.json"), meta)
    push_dir("r/figures", out)
    log(f"figs: done, {len(runs)} runs, groups {groups}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
