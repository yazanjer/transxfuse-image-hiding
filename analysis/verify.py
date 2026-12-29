"""Independent re-computation of the numbers quoted in the manuscript.

Seed means, SDs and CIs are recomputed from the per-run summaries (not from the precomputed
seed statistics), and checked against paper/tables/numbers.tex; every macro is listed with
its source. Writes paper/evidence_verified.md and exits non-zero on any mismatch.
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
B = json.load(open(os.path.join(HERE, "bundle_e1.json")))
S = B["summary"]
nums = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", open(os.path.join(ROOT, "paper", "tables", "numbers.tex")).read()))

TAG = {"TxfA": "e1_txf_n1", "HinA": "e1_hinet_n1", "TxfB": "e1_txf_n2", "MihB": "e1_deepmih_n2",
       "TxfC": "e1_txf_n3", "MihC": "e1_deepmih_n3"}
CH = {"Png": "png", "Jn": "jpeg90", "Js": "jpeg75", "Jf": "jpeg50"}
rows, bad = [], 0


def runs(cfg):
    return sorted(r for r in S if r.rsplit("-s", 1)[0] == cfg)


def check(name, val, src):
    global bad
    if name not in nums:
        return
    ok = abs(float(nums[name]) - val) <= 0.0051 + 1e-9
    bad += not ok
    rows.append(f"| `\\{name}` | {nums[name]} | {val:.4f} | {'ok' if ok else 'MISMATCH'} | {src} |")


for t, cfg in TAG.items():
    rs = runs(cfg)
    check(f"{t}Seeds", len(rs), f"number of evaluated runs of {cfg}: {', '.join(rs)}")
    for ds, dn in (("coco", ""), ("div2k", "Dk")):
        v = np.array([S[r]["best"][f"{ds}|png"]["stego_psnr"] for r in rs])
        check(f"{t}{dn}Stego", v.mean(), f"mean of summary.json best/{ds}|png/stego_psnr over {len(rs)} seeds")
        if len(v) > 1:
            check(f"{t}{dn}StegoSd", v.std(ddof=1), "sample SD over seeds")
        v = np.array([S[r]["best"][f"{ds}|png"]["stego_ssim"] for r in rs])
        check(f"{t}{dn}StegoSsim", v.mean(), f"mean best/{ds}|png/stego_ssim")
        for cn, c in CH.items():
            v = np.array([S[r]["best"][f"{ds}|{c}"]["rec_psnr_mean"] for r in rs])
            check(f"{t}{dn}Rec{cn}", v.mean(), f"mean best/{ds}|{c}/rec_psnr_mean")
            if len(v) > 1:
                check(f"{t}{dn}Rec{cn}Sd", v.std(ddof=1), "sample SD over seeds")
    comp = [0.5 * min(S[r]["best"]["coco|png"]["stego_psnr"], 45) + 0.25 * S[r]["best"]["coco|png"]["rec_psnr_mean"]
            + 0.25 * S[r]["best"]["coco|jpeg75"]["rec_psnr_mean"] for r in rs]
    check(f"{t}Comp", float(np.mean(comp)), "capped composite on COCO test, mean over seeds")

# the CI half-widths in the main table
tab = open(os.path.join(ROOT, "paper", "tables", "main_coco.tex")).read().splitlines()
for line, (t, cfg) in zip([l for l in tab if "&" in l], TAG.items()):
    rs = runs(cfg)
    v = np.array([S[r]["best"]["coco|png"]["stego_psnr"] for r in rs])
    if len(v) > 1:
        hw = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        got = float(re.sub(r"[^0-9.]", "", re.split(r"\\pm", line.split("&")[4])[1]))
        ok = abs(got - hw) < 0.0051
        bad += not ok
        rows.append(f"| Table 1 {cfg} stego CI | {got} | {hw:.4f} | {'ok' if ok else 'MISMATCH'} | t(0.975, n-1)*SD/sqrt(n) |")

# ablation and full-model seed ranges
seeds = runs("e1_txf_n1")
for cn, c in CH.items():
    v = [S[r]["best"][f"coco|{c}"]["rec_psnr_mean"] for r in seeds]
    check(f"TxfARange{cn}Lo", min(v), f"min over {seeds}, {c}")
    check(f"TxfARange{cn}Hi", max(v), f"max over {seeds}, {c}")
for t, cfg in {"NoSwin": "e1_abl_noswin", "NoCnn": "e1_abl_nocnn", "NoCross": "e1_abl_nocross",
               "NoGate": "e1_abl_nogate", "NoJpeg": "e1_abl_nojpeg"}.items():
    r = f"{cfg}-s0"
    check(f"Abl{t}Stego", S[r]["best"]["coco|png"]["stego_psnr"], f"{r} best stego")
    check(f"Abl{t}StegoD", S[r]["best"]["coco|png"]["stego_psnr"] - S["e1_txf_n1-s0"]["best"]["coco|png"]["stego_psnr"],
          f"{r} minus e1_txf_n1-s0 (difference of means = mean of paired differences)")
    for cn, c in CH.items():
        a = S[r]["best"][f"coco|{c}"]["rec_psnr_mean"]
        check(f"Abl{t}{cn}", a, f"{r} best {c}")
        check(f"Abl{t}{cn}D", a - S["e1_txf_n1-s0"]["best"][f"coco|{c}"]["rec_psnr_mean"], f"{r} minus e1_txf_n1-s0, {c}")

# paired differences: mean of per-group differences equals the difference of seed-averaged means
for t, (a, b) in {"A": ("e1_txf_n1", "e1_hinet_n1"), "B": ("e1_txf_n2", "e1_deepmih_n2"),
                  "C": ("e1_txf_n3", "e1_deepmih_n3")}.items():
    ma = np.mean([S[r]["best"]["coco|png"]["stego_psnr"] for r in runs(a)])
    mb = np.mean([S[r]["best"]["coco|png"]["stego_psnr"] for r in runs(b)])
    check(f"Pair{t}Stego", ma - mb, f"difference of seed-averaged means {a} - {b} (stego)")
    for cn, c in CH.items():
        ma = np.mean([S[r]["best"][f"coco|{c}"]["rec_psnr_mean"] for r in runs(a)])
        mb = np.mean([S[r]["best"][f"coco|{c}"]["rec_psnr_mean"] for r in runs(b)])
        check(f"Pair{t}{cn}", ma - mb, f"difference of seed-averaged means {a} - {b} ({c})")

checked = {re.match(r"\| `\\(\w+)`", r).group(1) for r in rows if r.startswith("| `")}
other = sorted(set(nums) - checked)
out = ["# Evidence verification: E-I manuscript numbers", "",
       "Source: `analysis/bundle_e1.json`, built from the `r/e1_*` result branches (summary.json, "
       "per_image_{best,final}.csv, history.json). Numbers recomputed independently from the per-run "
       "summaries and compared with the macros in `paper/tables/numbers.tex` (tolerance 0.005).", "",
       f"Result: {len(rows)} checks, {bad} mismatches.", "",
       "| Quantity | In paper | Recomputed | Status | Source |", "|---|---|---|---|---|", *rows, "",
       "Macros not recomputed here (taken directly from the per-image paired analysis in the bundle: "
       "CIs, d_z, fractions, best-checkpoint steps, parameter counts): " + ", ".join(f"`{o}`" for o in other), ""]
open(os.path.join(ROOT, "paper", "evidence_verified.md"), "w").write("\n".join(out))
print(f"{len(rows)} checks, {bad} mismatches")
sys.exit(1 if bad else 0)
