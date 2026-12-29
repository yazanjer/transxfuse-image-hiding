"""Tables and figures for the E-I manuscript, computed from analysis/bundle_e1.json
(built from results/: summaries, validation histories, per-image paired
statistics). Writes paper/figs/*.pdf|png and paper/tables/*.tex.

  python analysis/make_figs.py
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "paper", "figs")
TAB = os.path.join(ROOT, "paper", "tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

for f in font_manager.findSystemFonts():
    if "texgyretermes" in f.lower():
        font_manager.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
    "lines.linewidth": 1.0, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
})
DOUBLE, SINGLE = 7.16, 3.5  # inches (Elsevier double / single column)
COL = {"txf": "#2b5d8a", "hinet": "#b0703a", "deepmih": "#5e7d45", "abl": "#7a7a7a"}

B = json.load(open(os.path.join(HERE, "bundle_e1.json")))
SS, S, H, P, A = B["seed_stats"], B["summary"], B["history"], B["paired"], B["ablation"]
CH = ["png", "jpeg90", "jpeg75", "jpeg50"]
CHL = {"png": "PNG", "jpeg90": "JPEG 90", "jpeg75": "JPEG 75", "jpeg50": "JPEG 50"}
MAIN = [("e1_txf_n1", "TransXFuse", 1), ("e1_hinet_n1", "HiNet", 1),
        ("e1_txf_n2", "TransXFuse", 2), ("e1_deepmih_n2", "DeepMIH-style", 2),
        ("e1_txf_n3", "TransXFuse", 3), ("e1_deepmih_n3", "DeepMIH-style", 3)]
ABL = [("e1_abl_noswin", "w/o Swin branch"), ("e1_abl_nocnn", "w/o CNN branch"),
       ("e1_abl_nocross", "w/o cross-attention"), ("e1_abl_nogate", "w/o gate"),
       ("e1_abl_nojpeg", "w/o JPEG in loop")]
PARAMS = {"e1_txf_n1": 34.91, "e1_txf_n2": 34.91, "e1_txf_n3": 34.91, "e1_hinet_n1": 4.05,
          "e1_deepmih_n2": 9.02, "e1_deepmih_n3": 13.99, "e1_abl_noswin": 27.47, "e1_abl_nocnn": 25.21,
          "e1_abl_nocross": 33.32, "e1_abl_nogate": 31.38, "e1_abl_nojpeg": 34.91}


def color(cfg):
    return COL["txf"] if "txf" in cfg else COL["hinet"] if "hinet" in cfg else COL["deepmih"]


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def runs_of(cfg, completed=True):
    out = []
    for r in sorted(H):
        if r.rsplit("-s", 1)[0] == cfg and (not completed or r in S):
            out.append(r)
    return out


# ---------------------------------------------------------------- convergence curves
def fig_convergence():
    metrics = [("score", "Validation composite $S$ (dB)"), ("stego_psnr", "Stego PSNR (dB)"),
               ("rec_psnr_png", "Recovery PSNR, PNG (dB)"), ("rec_psnr_jpeg", "Recovery PSNR, JPEG 75 (dB)")]
    fig, axes = plt.subplots(3, 4, figsize=(DOUBLE, 5.0), sharex=True)
    for row, n in enumerate((1, 2, 3)):
        pair = [m for m in MAIN if m[2] == n]
        for col, (key, lab) in enumerate(metrics):
            ax = axes[row, col]
            lo_hi = []
            for cfg, name, _ in pair:
                rs = runs_of(cfg)
                steps = np.array([e["step"] for e in H[rs[0]]])
                ys = np.array([[e[key] for e in H[r]][:len(steps)] for r in rs if len(H[r]) >= len(steps)])
                mu, sd = ys.mean(0), ys.std(0, ddof=1) if len(ys) > 1 else np.zeros(len(steps))
                c = color(cfg)
                ax.plot(steps / 1000, mu, color=c, label=name)
                ax.fill_between(steps / 1000, mu - sd, mu + sd, color=c, alpha=0.2, lw=0)
                lo_hi += [(mu - sd).min(), (mu + sd).max()]
            ylo, yhi = min(lo_hi), max(lo_hi)
            pad = 0.08 * (yhi - ylo)
            ax.set_ylim(ylo - pad, yhi + pad)
            for cfg, name, _ in pair:
                c = color(cfg)
                for r in runs_of(cfg, completed=False):
                    if r in S:
                        continue
                    st = np.array([e["step"] / 1000 for e in H[r]])
                    yv = np.array([e[key] for e in H[r]])
                    status = B["status"][r]["status"]
                    diverged = r.startswith("e1_deepmih_n2-s1")
                    ax.plot(st, yv, color=c, ls=":", lw=0.9,
                            label="excluded run (diverged)" if diverged else "run in progress (not averaged)")
                    if diverged and yv.min() < ylo - pad:
                        ax.text(0.97, 0.04, "seed 1 diverged\n(off scale, excluded)", fontsize=5.5, color=c, va="bottom",
                                ha="right", transform=ax.transAxes)
            if row == 0:
                ax.set_title(lab)
            if col == 0:
                ax.set_ylabel(f"$N={n}$")
            if row == 2:
                ax.set_xlabel("Step ($\\times 10^3$)")
            ax.set_xlim(0.5, 10.3)
            ax.grid(alpha=0.25, lw=0.4)
            ax.axvspan(0.5, 1, color="0.88", lw=0, zorder=0)
            ax.axvspan(1, 3, color="0.95", lw=0, zorder=0)
    hl = {}
    for a in axes.flat:
        for h, l in zip(*a.get_legend_handles_labels()):
            hl.setdefault(l, h)
    fig.tight_layout(h_pad=0.6, w_pad=0.6, rect=(0, 0.04, 1, 1))
    fig.legend(list(hl.values()), list(hl.keys()), loc="lower center", ncol=len(hl), frameon=False)
    save(fig, "fig_convergence")


# ---------------------------------------------------------------- method x channel heatmaps
def fig_heatmaps():
    cols = ["stego"] + CH
    labels = ["Stego"] + [CHL[c] for c in CH]
    rows = [f"{name}, $N={n}$" for _, name, n in MAIN]
    mu = np.zeros((len(MAIN), len(cols)))
    sd = np.full_like(mu, np.nan)
    ns = []
    for i, (cfg, _, _) in enumerate(MAIN):
        o = SS["best"][cfg]
        ns.append(len(o["seeds"]))
        for j, c in enumerate(cols):
            v = o["coco|png|stego_psnr"] if c == "stego" else o[f"coco|{c}|rec_psnr_mean"]
            mu[i, j] = v[0]
            sd[i, j] = v[1] if v[1] is not None else np.nan
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.5), gridspec_kw={"width_ratios": [1, 1]})
    for ax, data, cmap, title, fmt in ((axes[0], mu, "cividis", "(a) Mean PSNR over seeds (dB)", "{:.2f}"),
                                       (axes[1], sd, "Greys", "(b) Across-seed SD (dB)", "{:.2f}")):
        im = ax.imshow(data, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(cols)), labels)
        ax.set_yticks(range(len(rows)), [f"{r} ({k})" for r, k in zip(rows, ns)] if ax is axes[0] else [""] * len(rows))
        ax.set_title(title)
        vmin, vmax = np.nanmin(data), np.nanmax(data)
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                v = data[i, j]
                if np.isnan(v):
                    continue
                t = fmt.format(v)
                if ax is axes[0] and not np.isnan(sd[i, j]):
                    t += f"\n$\\pm${sd[i, j]:.2f}"
                frac = (v - vmin) / (vmax - vmin + 1e-9)
                dark = frac < 0.55 if cmap == "cividis" else frac > 0.55
                ax.text(j, i, t, ha="center", va="center", fontsize=6, color="white" if dark else "black")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.outline.set_linewidth(0.4)
        cb.ax.tick_params(labelsize=6)
    fig.tight_layout(w_pad=0.5)
    save(fig, "fig_heatmap_grid")


def fig_ablation():
    cols = ["stego"] + CH
    labels = ["Stego"] + [CHL[c] for c in CH]
    d = np.zeros((len(ABL), len(cols)))
    lo = np.zeros_like(d)
    hi = np.zeros_like(d)
    for i, (cfg, _) in enumerate(ABL):
        for j, c in enumerate(cols):
            k = f"{cfg}-s0|coco|stego_psnr" if c == "stego" else f"{cfg}-s0|coco|{c}|rec_psnr_mean"
            d[i, j], (lo[i, j], hi[i, j]) = A[k]["mean_diff"], A[k]["ci"]
    lim = np.abs(d).max()
    seeds = [f"e1_txf_n1-s{k}" for k in range(3)]
    fig, ax = plt.subplots(figsize=(SINGLE, 2.0))
    im = ax.imshow(d, cmap="PuOr", vmin=-lim, vmax=lim, aspect="auto")
    for i, (cfg, _) in enumerate(ABL):
        r = f"{cfg}-s0"
        for j, c in enumerate(cols):
            get = (lambda x: S[x]["best"]["coco|png"]["stego_psnr"]) if c == "stego" else \
                (lambda x, c=c: S[x]["best"][f"coco|{c}"]["rec_psnr_mean"])
            rng = [get(x) for x in seeds]
            inside = min(rng) <= get(r) <= max(rng)
            ax.text(j, i, f"{d[i, j]:+.2f}" + ("$^{\\dagger}$" if inside else ""), ha="center", va="center",
                    fontsize=7, color="white" if abs(d[i, j]) > 0.6 * lim else "black")
    ax.set_xticks(range(len(cols)), labels)
    ax.set_yticks(range(len(ABL)), [a[1] for a in ABL])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("$\\Delta$ PSNR vs. full model (dB)", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    cb.outline.set_linewidth(0.4)
    fig.tight_layout()
    save(fig, "fig_ablation_delta")


def fig_tradeoff():
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.5), sharex=True)
    mk = {1: "o", 2: "s", 3: "^"}
    for ax, ch in zip(axes, ("png", "jpeg75")):
        for cfg, name, n in MAIN:
            xs = [S[r]["best"]["coco|png"]["stego_psnr"] for r in runs_of(cfg)]
            ys = [S[r]["best"][f"coco|{ch}"]["rec_psnr_mean"] for r in runs_of(cfg)]
            ax.scatter(xs, ys, marker=mk[n], s=22, facecolor="none" if "txf" not in cfg else color(cfg),
                       edgecolor=color(cfg), lw=0.9, label=f"{name}, $N={n}$")
        for cfg, lab in ABL:
            r = f"{cfg}-s0"
            ax.scatter(S[r]["best"]["coco|png"]["stego_psnr"], S[r]["best"][f"coco|{ch}"]["rec_psnr_mean"],
                       marker="x", s=16, color=COL["abl"], lw=0.8, label="TransXFuse ablations ($N=1$)"
                       if cfg == ABL[0][0] else None)
        ax.set_xlabel("Stego PSNR (dB)")
        ax.set_ylabel(f"Recovery PSNR, {CHL[ch]} (dB)")
        ax.grid(alpha=0.25, lw=0.4)
        ax.set_title(f"({'a' if ch == 'png' else 'b'}) {CHL[ch]} channel")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    save(fig, "fig_tradeoff")


# ---------------------------------------------------------------- tables
def fmt(v, d=2):
    m, s, hw = v
    if hw is None:
        return f"{m:.{d}f}"
    return f"{m:.{d}f} $\\pm$ {hw:.{d}f}"


def table_main(dataset="coco", tag="best"):
    """One row per method; within each N the better mean per column is set in bold
    (higher PSNR/SSIM, lower LPIPS)."""
    metrics = [("png", "stego_psnr", 2, 1), ("png", "stego_ssim", 3, 1), ("png", "stego_lpips", 4, -1)]
    metrics += [(c, "rec_psnr_mean", 2, 1) for c in CH]
    best = {}
    for n in (1, 2, 3):
        cfgs = [cfg for cfg, _, m in MAIN if m == n]
        for ch, key, _, sgn in metrics:
            vals = {cfg: SS[tag][cfg][f"{dataset}|{ch}|{key}"][0] for cfg in cfgs}
            best[(n, ch, key)] = max(vals, key=lambda c: sgn * vals[c])
    lines = []
    for cfg, name, n in MAIN:
        o = SS[tag][cfg]
        row = [f"{name}", str(n), str(len(o["seeds"])), f"{PARAMS[cfg]:.2f}"]
        for ch, key, d, _ in metrics:
            cell = fmt(o[f"{dataset}|{ch}|{key}"], d)
            if best[(n, ch, key)] == cfg:
                cell = "$" + r"\pm".join(r"\mathbf{" + x.strip() + "}" for x in cell.split("$\\pm$")) + "$"
            row.append(cell)
        lines.append(" & ".join(row) + r" \\")
        if n in (1, 2) and "txf" not in cfg:
            lines.append(r"\addlinespace")
    return "\n".join(lines)


def table_paired(tag="best"):
    out = []
    names = {"e1_txf_n1": "TransXFuse -- HiNet ($N=1$)", "e1_txf_n2": "TransXFuse -- DeepMIH-style ($N=2$)",
             "e1_txf_n3": "TransXFuse -- DeepMIH-style ($N=3$)"}
    for a, b in (("e1_txf_n1", "e1_hinet_n1"), ("e1_txf_n2", "e1_deepmih_n2"), ("e1_txf_n3", "e1_deepmih_n3")):
        for j, (lab, key) in enumerate([("Stego", "stego_psnr")] + [(CHL[c], f"{c}|rec_psnr_mean") for c in CH]):
            x = P[f"{tag}|{a}|{b}|coco|{key}"]
            p = x["wilcoxon_p"]
            ptxt = "$<10^{-100}$" if p < 1e-100 else f"{p:.1e}"
            first = names[a] if j == 0 else ""
            out.append(f"{first} & {lab} & {x['mean_diff']:+.2f} & [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}] & "
                       f"{x['dz']:+.2f} & {100 * x['frac_a_better']:.1f} & {ptxt} \\\\")
        out.append(r"\addlinespace")
    return "\n".join(out[:-1])


def table_ablation():
    """Full model (seed 0) and the five ablations; the best value per column in bold."""
    rows = [("Full model (seed 0)", "e1_txf_n1-s0", "e1_txf_n1")] + [(lab, f"{cfg}-s0", cfg) for cfg, lab in ABL]
    cols = ["stego"] + CH

    def val(r, c):
        return S[r]["best"]["coco|png"]["stego_psnr"] if c == "stego" else S[r]["best"][f"coco|{c}"]["rec_psnr_mean"]
    best = {c: max(rows, key=lambda x: val(x[1], c))[1] for c in cols}
    out = []
    for lab, r, cfg in rows:
        cells = [lab, f"{PARAMS[cfg]:.2f}"]
        for c in cols:
            v = f"{val(r, c):.2f}"
            v = r"$\mathbf{" + v + "}$" if best[c] == r else v
            if r != "e1_txf_n1-s0":
                k = f"{r}|coco|stego_psnr" if c == "stego" else f"{r}|coco|{c}|rec_psnr_mean"
                v += f" ({A[k]['mean_diff']:+.2f})"
            cells.append(v)
        out.append(" & ".join(cells) + (r" \\ \midrule" if r == "e1_txf_n1-s0" else r" \\"))
    return "\n".join(out)


def table_best_final():
    out = []
    for cfg, name, n in MAIN:
        for r in runs_of(cfg):
            b, f = S[r]["best"], S[r]["final"]
            out.append(f"{name} & {n} & {r[-1]} & {b['step']} & "
                       f"{b['coco|png']['stego_psnr']:.2f} / {f['coco|png']['stego_psnr']:.2f} & "
                       f"{b['coco|png']['rec_psnr_mean']:.2f} / {f['coco|png']['rec_psnr_mean']:.2f} & "
                       f"{b['coco|jpeg75']['rec_psnr_mean']:.2f} / {f['coco|jpeg75']['rec_psnr_mean']:.2f} \\\\")
    return "\n".join(out)


def composite_test():
    out = {}
    for cfg, _, _ in MAIN:
        v = []
        for r in runs_of(cfg):
            x = S[r]["best"]
            v.append(0.5 * min(x["coco|png"]["stego_psnr"], 45) + 0.25 * x["coco|png"]["rec_psnr_mean"]
                     + 0.25 * x["coco|jpeg75"]["rec_psnr_mean"])
        out[cfg] = (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else None, len(v))
    return out


if __name__ == "__main__":
    fig_convergence()
    fig_heatmaps()
    fig_ablation()
    fig_tradeoff()
    open(os.path.join(TAB, "main_coco.tex"), "w").write(table_main("coco"))
    open(os.path.join(TAB, "main_div2k.tex"), "w").write(table_main("div2k"))
    open(os.path.join(TAB, "paired.tex"), "w").write(table_paired())
    open(os.path.join(TAB, "ablation.tex"), "w").write(table_ablation())
    open(os.path.join(TAB, "best_final.tex"), "w").write(table_best_final())
    json.dump(composite_test(), open(os.path.join(TAB, "composite_test.json"), "w"), indent=1)
    print(json.dumps(composite_test(), indent=1))


# ---------------------------------------------------------------- numbers used in the prose
def write_macros():
    """paper/tables/numbers.tex: every number quoted in the text is a macro computed here."""
    tag = {"e1_txf_n1": "TxfA", "e1_hinet_n1": "HinA", "e1_txf_n2": "TxfB", "e1_deepmih_n2": "MihB",
           "e1_txf_n3": "TxfC", "e1_deepmih_n3": "MihC"}
    chn = {"png": "Png", "jpeg90": "Jn", "jpeg75": "Js", "jpeg50": "Jf"}
    m = []

    def add(name, val):
        m.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    for cfg, t in tag.items():
        o = SS["best"][cfg]
        add(f"{t}Seeds", len(o["seeds"]))
        for ds, dn in (("coco", ""), ("div2k", "Dk")):
            add(f"{t}{dn}Stego", f"{o[f'{ds}|png|stego_psnr'][0]:.2f}")
            add(f"{t}{dn}StegoSsim", f"{o[f'{ds}|png|stego_ssim'][0]:.3f}")
            for c, cn in chn.items():
                v = o[f"{ds}|{c}|rec_psnr_mean"]
                add(f"{t}{dn}Rec{cn}", f"{v[0]:.2f}")
                if v[1] is not None:
                    add(f"{t}{dn}Rec{cn}Sd", f"{v[1]:.2f}")
            if o[f"{ds}|png|stego_psnr"][1] is not None:
                add(f"{t}{dn}StegoSd", f"{o[f'{ds}|png|stego_psnr'][1]:.2f}")
        add(f"{t}Params", f"{PARAMS[cfg]:.2f}")
    comp = composite_test()
    for cfg, t in tag.items():
        add(f"{t}Comp", f"{comp[cfg][0]:.2f}")
    pairs = {("e1_txf_n1", "e1_hinet_n1"): "A", ("e1_txf_n2", "e1_deepmih_n2"): "B", ("e1_txf_n3", "e1_deepmih_n3"): "C"}
    for (a, b), t in pairs.items():
        x = P[f"best|{a}|{b}|coco|stego_psnr"]
        add(f"Pair{t}Stego", f"{x['mean_diff']:+.2f}")
        add(f"Pair{t}StegoLo", f"{x['ci'][0]:+.2f}")
        add(f"Pair{t}StegoHi", f"{x['ci'][1]:+.2f}")
        add(f"Pair{t}StegoDz", f"{x['dz']:.2f}")
        add(f"Pair{t}StegoAbs", f"{abs(x['mean_diff']):.2f}")
        for c, cn in chn.items():
            x = P[f"best|{a}|{b}|coco|{c}|rec_psnr_mean"]
            add(f"Pair{t}{cn}", f"{x['mean_diff']:+.2f}")
            add(f"Pair{t}{cn}Lo", f"{x['ci'][0]:+.2f}")
            add(f"Pair{t}{cn}Hi", f"{x['ci'][1]:+.2f}")
            add(f"Pair{t}{cn}Frac", f"{100 * x['frac_a_better']:.1f}")
            add(f"Pair{t}{cn}Abs", f"{abs(x['mean_diff']):.2f}")
    # full-model seed ranges (N = 1) used to read the single-seed ablations
    seeds = [f"e1_txf_n1-s{k}" for k in range(3)]
    for c, cn in chn.items():
        v = [S[r]["best"][f"coco|{c}"]["rec_psnr_mean"] for r in seeds]
        add(f"TxfARange{cn}Lo", f"{min(v):.2f}")
        add(f"TxfARange{cn}Hi", f"{max(v):.2f}")
    v = [S[r]["best"]["coco|png"]["stego_psnr"] for r in seeds]
    add("TxfARangeStegoLo", f"{min(v):.2f}")
    add("TxfARangeStegoHi", f"{max(v):.2f}")
    ab = {"e1_abl_noswin": "NoSwin", "e1_abl_nocnn": "NoCnn", "e1_abl_nocross": "NoCross",
          "e1_abl_nogate": "NoGate", "e1_abl_nojpeg": "NoJpeg"}
    for cfg, t in ab.items():
        r = f"{cfg}-s0"
        add(f"Abl{t}Stego", f"{S[r]['best']['coco|png']['stego_psnr']:.2f}")
        add(f"Abl{t}StegoD", f"{A[f'{r}|coco|stego_psnr']['mean_diff']:+.2f}")
        add(f"Abl{t}StegoDAbs", f"{abs(A[f'{r}|coco|stego_psnr']['mean_diff']):.2f}")
        for c, cn in chn.items():
            add(f"Abl{t}{cn}", f"{S[r]['best'][f'coco|{c}']['rec_psnr_mean']:.2f}")
            add(f"Abl{t}{cn}D", f"{A[f'{r}|coco|{c}|rec_psnr_mean']['mean_diff']:+.2f}")
            add(f"Abl{t}{cn}DAbs", f"{abs(A[f'{r}|coco|{c}|rec_psnr_mean']['mean_diff']):.2f}")
    b0 = S["e1_txf_n1-s0"]["best"]
    add("TxfAzeroStego", f"{b0['coco|png']['stego_psnr']:.2f}")
    for c, cn in chn.items():
        add(f"TxfAzero{cn}", f"{b0[f'coco|{c}']['rec_psnr_mean']:.2f}")
    # best-checkpoint steps of the N = 3 TransXFuse seeds
    for r in runs_of("e1_txf_n3"):
        k = "abc"[int(r[-1])]
        add(f"TxfCBestStep{k}", S[r]["best"]["step"])
        add(f"TxfCFinalStego{k}", f"{S[r]['final']['coco|png']['stego_psnr']:.2f}")
        add(f"TxfCFinalPng{k}", f"{S[r]['final']['coco|png']['rec_psnr_mean']:.2f}")
    open(os.path.join(TAB, "numbers.tex"), "w").write("\n".join(m) + "\n")



if __name__ == "__main__":
    write_macros()
