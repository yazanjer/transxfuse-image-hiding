"""Final test evaluation (COCO val2017, DIV2K valid). Touches the test sets only here.

For each checkpoint in {best, final}, each test set and each channel in
``eval.channels`` (png = lossless 8-bit; jpegQ = Pillow/libjpeg at quality Q, 4:2:0),
writes one row per (group, channel) to per_image.csv with stable keys
(set, group, cover file, secret files) so paired statistics can join runs exactly,
and a summary.json of means. Clean and channel conditions are separate rows, never blended.

Usage: python -m transxfuse.evaluate configs/e1_txf_n1.yaml seed=0
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Dict, List

import numpy as np
import torch

from .channels.real import apply_channel
from .data import EvalSet, read_split
from .metrics import LPIPSMetric, psnr, ssim
from .models import build_model
from .utils import config_hash, env_info, load_config, log, push_dir, save_json


def parse_channel(ch: str):
    if ch == "png":
        return "png", None
    if ch.startswith("jpeg"):
        return "jpeg", int(ch[4:])
    raise ValueError(ch)


@torch.no_grad()
def eval_checkpoint(model, sets: List[EvalSet], channels: List[str], n: int, device, lp, batch: int) -> List[Dict]:
    rows: List[Dict] = []
    model.eval()
    for es in sets:
        keys = es.keys()
        torch.manual_seed(1234)
        for idx, cover, secrets in es.batches(n, batch, device):
            stego, _ = model.hide(cover, secrets)
            stego = stego.float()
            stego8 = apply_channel(stego, "png")
            sp, ss, sl = psnr(stego8, cover), ssim(stego8, cover), lp(stego8, cover)
            linf = (stego8 - cover).abs().flatten(1).amax(1) * 255.0
            for ch in channels:
                kind, q = parse_channel(ch)
                x = apply_channel(stego, kind, q)
                rec = model.reveal(x).float()
                per = []
                for k in range(n):
                    r, s = rec[:, 3 * k:3 * k + 3], secrets[:, 3 * k:3 * k + 3]
                    per.append((psnr(r, s), ssim(r, s), lp(r, s)))
                for j, gi in enumerate(idx):
                    row = {**{kk: (";".join(vv) if isinstance(vv, list) else vv) for kk, vv in keys[gi].items()},
                           "channel": ch, "stego_psnr": float(sp[j]), "stego_ssim": float(ss[j]),
                           "stego_lpips": float(sl[j]), "stego_linf255": float(linf[j])}
                    for k, (a, b, c) in enumerate(per):
                        row[f"rec{k + 1}_psnr"], row[f"rec{k + 1}_ssim"], row[f"rec{k + 1}_lpips"] = float(a[j]), float(b[j]), float(c[j])
                    row["rec_psnr_mean"] = float(np.mean([float(a[j]) for a, _, _ in per]))
                    row["rec_ssim_mean"] = float(np.mean([float(b[j]) for _, b, _ in per]))
                    rows.append(row)
    return rows


def summarise(rows: List[Dict]) -> Dict:
    out: Dict = {}
    for r in rows:
        key = f"{r['set']}|{r['channel']}"
        out.setdefault(key, []).append(r)
    summ = {}
    for key, rs in out.items():
        cols = [c for c in rs[0] if c.endswith(("psnr", "ssim", "lpips", "linf255", "_mean"))]
        summ[key] = {"n": len(rs), **{c: float(np.mean([x[c] for x in rs])) for c in cols}}
    return summ


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    seed = int(cfg.get("seed", 0))
    run = (cfg.get("run") or os.path.splitext(os.path.basename(args.config))[0]) + f"-s{seed}"
    work = os.environ.get("WORK", "/workspace")
    data_dir = os.environ.get("DATA_DIR", cfg.get("data_dir", os.path.join(work, "data")))
    ckpt_dir = os.path.join(os.environ.get("CKPT_DIR", os.path.join(work, "ckpt")), run)
    out_dir = os.path.join(os.environ.get("OUT_DIR", os.path.join(work, "out")), run, "eval")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n, e = int(cfg["n_secrets"]), cfg["eval"]
    size = cfg["train"]["size"]
    sets = [EvalSet("coco", read_split(data_dir, "coco"), size, e.get("coco_groups"), os.path.join(data_dir, "cache")),
            EvalSet("div2k", read_split(data_dir, "div2k"), size, e.get("div2k_groups"), os.path.join(data_dir, "cache"))]
    done = os.path.join(out_dir, "summary.json")
    if os.path.exists(done):  # relaunch: skip an evaluation that already completed for this config
        with open(done, encoding="utf-8") as fh:
            prev = json.load(fh)
        tags = e.get("checkpoints", ["best", "final"])
        if prev.get("config_hash") == config_hash(cfg) and all(
                "summary" in prev.get("checkpoints", {}).get(t, {}) for t in tags):
            log(f"{run}: evaluation already complete; nothing to do")
            return 0
    lp = LPIPSMetric(device, cfg.get("lpips_pretrained", True))
    model = build_model(cfg["model"], n).to(device)
    report = {"run": run, "config_hash": config_hash(cfg), "env": env_info(), "sets": [s.describe() for s in sets],
              "channels": e["channels"], "checkpoints": {}}
    for tag in e.get("checkpoints", ["best", "final"]):
        path = os.path.join(ckpt_dir, f"{tag}.pt")
        if not os.path.exists(path):
            log(f"{run}: missing {tag}.pt, skipped (recorded)")
            report["checkpoints"][tag] = {"missing": True}
            continue
        st = torch.load(path, map_location=device, weights_only=False)
        if st.get("config_hash") != report["config_hash"]:
            log(f"{run}: {tag}.pt config hash mismatch; refusing to evaluate")
            report["checkpoints"][tag] = {"hash_mismatch": True}
            continue
        model.load_state_dict(st["model"])
        rows = eval_checkpoint(model, sets, e["channels"], n, device, lp, e.get("batch", 16))
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"per_image_{tag}.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        report["checkpoints"][tag] = {"step": st.get("step"), "status": st.get("status"), "summary": summarise(rows)}
        log(f"{run}: evaluated {tag} (step {st.get('step')})")
    save_json(os.path.join(out_dir, "summary.json"), report)
    push_dir(f"r/{run}", os.path.dirname(out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
