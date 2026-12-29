"""Builds analysis/bundle_e1.json from the run results.

The per-run results are in results/<run>/ (status.json, history.json, eval/summary.json,
eval/per_image_{best,final}.csv):

  python analysis/build_bundle.py results

The bundle holds the per-run summaries, validation histories, seed statistics (mean, SD and
t-based 95% CI half-width), paired per-image comparisons (seed-averaged per group; bootstrap CI
of the mean difference with 10,000 resamples, Wilcoxon signed-rank p, d_z, fraction of groups
in which the first model is better) and the ablation comparisons against e1_txf_n1-s0.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), "results")
CH = ["png", "jpeg90", "jpeg75", "jpeg50"]
SETS = ["coco", "div2k"]
COMPS = [("e1_txf_n1", "e1_hinet_n1"), ("e1_txf_n2", "e1_deepmih_n2"), ("e1_txf_n3", "e1_deepmih_n3")]
HKEYS = ("step", "score", "best", "lr", "loss", "stego_psnr", "rec_psnr_png", "rec_psnr_jpeg", "c_mse", "s_clean")
rng = np.random.default_rng(0)


def load_all():
    S, H, ST, PI = {}, {}, {}, {}
    for d in sorted(glob.glob(os.path.join(SRC, "e1_*"))):
        r = os.path.basename(d)
        ST[r] = json.load(open(d + "/status.json"))
        H[r] = [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in e.items() if k in HKEYS}
                for e in json.load(open(d + "/history.json"))]
        if not os.path.exists(d + "/eval/summary.json"):
            continue
        s = json.load(open(d + "/eval/summary.json"))
        out = {"config_hash": s["config_hash"], "gpu": s["env"]["gpu"], "commit": s["env"]["commit"]}
        for tag, c in s["checkpoints"].items():
            o = {"step": c["step"]}
            for k, m in c["summary"].items():
                lp = [v for kk, v in m.items() if kk.startswith("rec") and kk.endswith("_lpips")]
                o[k] = {kk: round(m[kk], 4) for kk in ("stego_psnr", "stego_ssim", "stego_lpips", "stego_linf255",
                                                       "rec_psnr_mean", "rec_ssim_mean")}
                o[k]["rec_lpips_mean"] = round(float(np.mean(lp)), 4)
                o[k]["rec_psnr_each"] = [round(m[kk], 3) for kk in sorted(m)
                                         if kk.startswith("rec") and kk.endswith("_psnr") and kk[3].isdigit()]
            out[tag] = o
        S[r] = out
        for tag in ("best", "final"):
            PI[(r, tag)] = pd.read_csv(d + f"/eval/per_image_{tag}.csv")
    return S, H, ST, PI


S, H, ST, PI = load_all()
cfgs = sorted({r.rsplit("-s", 1)[0] for r in S})


def runs(c):
    return [r for r in S if r.rsplit("-s", 1)[0] == c]


def seed_stats(tag):
    out = {}
    for c in cfgs:
        rs = runs(c)
        o = {"seeds": [int(r.rsplit("-s", 1)[1]) for r in rs], "steps": [S[r][tag]["step"] for r in rs]}
        for st in SETS:
            for ch in CH:
                k = f"{st}|{ch}"
                for m in ("stego_psnr", "stego_ssim", "stego_lpips", "rec_psnr_mean", "rec_ssim_mean", "rec_lpips_mean"):
                    v = np.array([S[r][tag][k][m] for r in rs])
                    n = len(v)
                    sd = float(v.std(ddof=1)) if n > 1 else None
                    hw = float(stats.t.ppf(.975, n - 1) * sd / np.sqrt(n)) if n > 1 else None
                    o[f"{k}|{m}"] = [round(float(v.mean()), 4), None if sd is None else round(sd, 4),
                                     None if hw is None else round(hw, 4)]
        out[c] = o
    return out


def pi_run(r, tag, st, ch, m):
    df = PI[(r, tag)]
    return df[(df.set == st) & (df.channel == ch)].sort_values("group")[m].to_numpy()


def per_img(c, tag, st, ch, m):
    return np.mean([pi_run(r, tag, st, ch, m) for r in runs(c)], axis=0)


def paired(a, b, B=10000):
    d = a - b
    n = len(d)
    bm = d[rng.integers(0, n, (B, n))].mean(1)
    w = stats.wilcoxon(a, b)
    return {"mean_diff": round(float(d.mean()), 4),
            "ci": [round(float(np.percentile(bm, 2.5)), 4), round(float(np.percentile(bm, 97.5)), 4)],
            "wilcoxon_p": float(w.pvalue), "dz": round(float(d.mean() / d.std(ddof=1)), 3),
            "frac_a_better": round(float((d > 0).mean()), 4), "n": n}


P = {}
for tag in ("best", "final"):
    for a, b in COMPS:
        for st in SETS:
            P[f"{tag}|{a}|{b}|{st}|stego_psnr"] = paired(per_img(a, tag, st, "png", "stego_psnr"),
                                                         per_img(b, tag, st, "png", "stego_psnr"))
            for ch in CH:
                P[f"{tag}|{a}|{b}|{st}|{ch}|rec_psnr_mean"] = paired(per_img(a, tag, st, ch, "rec_psnr_mean"),
                                                                     per_img(b, tag, st, ch, "rec_psnr_mean"))
A = {}
base = ("e1_txf_n1-s0", "best")
for r in [x for x in S if "_abl_" in x]:
    for st in SETS:
        A[f"{r}|{st}|stego_psnr"] = paired(pi_run(r, "best", st, "png", "stego_psnr"),
                                           pi_run(*base, st, "png", "stego_psnr"), B=5000)
        for ch in CH:
            A[f"{r}|{st}|{ch}|rec_psnr_mean"] = paired(pi_run(r, "best", st, ch, "rec_psnr_mean"),
                                                       pi_run(*base, st, ch, "rec_psnr_mean"), B=5000)
SS = {"best": seed_stats("best"), "final": seed_stats("final")}
PIA = {c: {"stego": np.round(per_img(c, "best", "coco", "png", "stego_psnr"), 2).tolist(),
           "png": np.round(per_img(c, "best", "coco", "png", "rec_psnr_mean"), 2).tolist(),
           "jpeg75": np.round(per_img(c, "best", "coco", "jpeg75", "rec_psnr_mean"), 2).tolist()}
       for c in ["e1_txf_n1", "e1_hinet_n1", "e1_txf_n2", "e1_deepmih_n2", "e1_txf_n3", "e1_deepmih_n3"]}
bundle = {"summary": S, "history": H, "status": ST, "seed_stats": SS, "paired": P, "ablation": A, "per_image": PIA}
json.dump(bundle, open(os.path.join(HERE, "bundle_e1.json"), "w"))
print(f"{len(S)} evaluated runs, {len(H)} histories -> analysis/bundle_e1.json")
