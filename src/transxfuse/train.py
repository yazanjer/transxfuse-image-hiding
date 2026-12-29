"""Training loop shared by TransXFuse and the baselines.

Pre-declared rules (see PREREGISTRATION.md; changing them after launch is not allowed):
* fixed step budget, AdamW, linear warm-up then cosine decay to lr_min, grad-clip;
* validation every ``val.every`` steps on the held-out val split only;
* checkpoint selection: highest composite
      S = w_s * PSNR(stego, cover) + w_c * PSNR_rec(clean) + w_j * PSNR_rec(JPEG q_val)
  on val; the final checkpoint is always kept and reported as well;
* kill rules: non-finite loss -> run killed (status ``killed_nan``); 20 consecutive non-finite
  gradient norms -> run killed (status ``killed_diverged``, added 25 Sep after a divergence);
  no improvement of S for ``val.patience_evals`` consecutive validations -> stopped
  (status ``stopped_patience``); both statuses are reported, never dropped.

Usage:  python -m transxfuse.train configs/e1_txf_n1.yaml [seed=1] [train.steps=500]
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Dict, Iterator, List

import torch
from torch.utils.data import DataLoader, Sampler

from .channels.diffjpeg import diff_jpeg, quantize_8bit
from .channels.real import apply_channel
from .data import EvalSet, RandomCropDataset, read_split, split_batch
from .losses import build_loss
from .metrics import psnr
from .models import build_model, count_params
from .utils import (atomic_torch_save, config_hash, env_info, load_config, log, push_dir,
                    save_json, seed_everything)

EXIT_OK, EXIT_NAN, EXIT_PATIENCE = 0, 3, 0


class EpochBatchSampler(Sampler[List[int]]):
    """Seeded permutation per epoch, consecutive chunks of ``batch``; resumable at any step."""

    def __init__(self, n: int, batch: int, seed: int, start_step: int = 0):
        self.n, self.batch, self.seed, self.start_step = n, batch, seed, start_step
        self.per_epoch = n // batch
        if self.per_epoch < 1:
            raise ValueError(f"dataset of {n} images is smaller than one batch of {batch}")

    def __iter__(self) -> Iterator[List[int]]:
        step = self.start_step
        while True:
            epoch, off = divmod(step, self.per_epoch)
            g = torch.Generator().manual_seed(self.seed * 7919 + epoch)
            perm = torch.randperm(self.n, generator=g).tolist()
            for b in range(off, self.per_epoch):
                # items are encoded as epoch * n + index so the dataset can vary crops by epoch
                yield [epoch * self.n + i for i in perm[b * self.batch:(b + 1) * self.batch]]
                step += 1

    def __len__(self) -> int:  # infinite; DataLoader only needs it for progress bars
        return 10 ** 12


def lr_at(step: int, t: Dict) -> float:
    base, warm, total, lo = t["lr"], t["warmup"], t["steps"], t.get("lr_min", 0.0)
    if step < warm:
        return base * (step + 1) / warm
    p = min(1.0, (step - warm) / max(1, total - warm))
    return lo + 0.5 * (base - lo) * (1 + math.cos(math.pi * p))


def curriculum(step: int, c: Dict) -> float:
    """Warm-up curriculum shared by all methods: 0 for ``hold`` steps (float stego, no channel;
    TransXFuse additionally uses its MSE warm-up objective), then a linear ramp to 1 over
    ``ramp`` steps (quantised and JPEG paths on; TransXFuse objective blended in)."""
    hold, ramp = int(c.get("hold", 0)), int(c.get("ramp", 0))
    if step < hold:
        return 0.0
    if ramp > 0 and step < hold + ramp:
        return (step - hold + 1) / ramp
    return 1.0


def composite(v: Dict[str, float], w: Dict[str, float], stego_cap: float = 45.0) -> float:
    """Stego PSNR is capped: an unmodified cover scores 100 dB (identical 8-bit image), which
    would otherwise make the trivial no-hiding solution the best checkpoint."""
    return (w["stego"] * min(v["stego_psnr"], stego_cap) + w["rec_clean"] * v["rec_psnr_png"]
            + w["rec_jpeg"] * v["rec_psnr_jpeg"])


@torch.no_grad()
def validate(model, vset: EvalSet, n: int, device, jpeg_q: int, batch: int = 16) -> Dict[str, float]:
    model.eval()
    acc: Dict[str, List[torch.Tensor]] = {"stego_psnr": [], "rec_psnr_png": [], "rec_psnr_jpeg": []}
    g = torch.random.get_rng_state()
    torch.manual_seed(1234)  # the INN baselines sample z at reveal time; fix it for comparability
    for _, cover, secrets in vset.batches(n, batch, device):
        stego, _ = model.hide(cover, secrets)
        stego = stego.float()
        acc["stego_psnr"].append(psnr(stego, cover))
        for ch, key in (("png", "rec_psnr_png"), ("jpeg", "rec_psnr_jpeg")):
            x = apply_channel(stego, ch, jpeg_q if ch == "jpeg" else None)
            rec = model.reveal(x).float()
            per = torch.stack([psnr(rec[:, 3 * k:3 * k + 3], secrets[:, 3 * k:3 * k + 3]) for k in range(n)]).mean(0)
            acc[key].append(per)
    torch.random.set_rng_state(g)
    model.train()
    return {k: float(torch.cat(v).mean()) for k, v in acc.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    seed = int(cfg.get("seed", 0))
    run = cfg.get("run") or os.path.splitext(os.path.basename(args.config))[0]
    run = f"{run}-s{seed}"
    work = os.environ.get("WORK", "/workspace")
    data_dir = os.environ.get("DATA_DIR", cfg.get("data_dir", os.path.join(work, "data")))
    out_dir = os.path.join(os.environ.get("OUT_DIR", os.path.join(work, "out")), run)
    ckpt_dir = os.path.join(os.environ.get("CKPT_DIR", os.path.join(work, "ckpt")), run)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    seed_everything(seed, cfg.get("deterministic", True), cfg.get("cudnn_benchmark", False))
    mem_fmt = torch.channels_last if cfg.get("channels_last", False) else torch.contiguous_format
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t, v, n = cfg["train"], cfg["val"], int(cfg["n_secrets"])
    chash = config_hash(cfg)

    model = build_model(cfg["model"], n).to(device, memory_format=mem_fmt)
    loss_fn = build_loss(cfg["model"]["kind"], cfg.get("loss", {}), cfg.get("lpips_pretrained", True)).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=t["lr"],
                            betas=tuple(t.get("betas", (0.9, 0.999))), eps=t.get("eps", 1e-8),
                            weight_decay=t.get("weight_decay", 0.0))
    start, best, since_best, history = 0, -1e9, 0, []
    resume_rng = None
    last = os.path.join(ckpt_dir, "last.pt")
    final = os.path.join(ckpt_dir, "final.pt")
    if os.path.exists(final) and torch.load(final, map_location="cpu", weights_only=False).get("config_hash") == chash:
        log(f"{run} already complete (final.pt present); nothing to do")  # relaunch after pre-emption
        return EXIT_OK
    if os.path.exists(last):
        st = torch.load(last, map_location=device, weights_only=False)
        if st.get("config_hash") != chash:
            log(f"refusing to resume {run}: config hash {st.get('config_hash')} != {chash}")
            return 2
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        start, best, since_best, history = st["step"], st["best"], st["since_best"], st["history"]
        resume_rng = st["torch_rng"]
        log(f"resumed {run} at step {start}")

    train_files = read_split(data_dir, "train")
    val_files = read_split(data_dir, "val")
    per_step = t["batch"] * (n + 1)
    ds = RandomCropDataset(train_files, t["size"], seed)
    loader = DataLoader(ds, batch_sampler=EpochBatchSampler(len(ds), per_step, seed, start),
                        num_workers=t.get("workers", 8), pin_memory=device.type == "cuda",
                        persistent_workers=t.get("workers", 8) > 0, prefetch_factor=4 if t.get("workers", 8) > 0 else None,
                        generator=torch.Generator().manual_seed(seed))  # keeps the global RNG untouched
    vset = EvalSet("val", val_files, t["size"], v.get("groups"), os.path.join(data_dir, "cache"))
    qgen = torch.Generator().manual_seed(seed * 31 + 7)
    for _ in range(start):  # keep the quality stream aligned on resume
        torch.randint(t["q_lo"], t["q_hi"] + 1, (t["batch"],), generator=qgen)
    amp = device.type == "cuda" and cfg.get("precision", "bf16") == "bf16"

    meta = {"run": run, "config": cfg, "config_hash": chash, "env": env_info(), "params": count_params(model),
            "train_images": len(train_files), "val": vset.describe(), "data_dir": data_dir}
    save_json(os.path.join(out_dir, "meta.json"), meta)
    log(f"{run}: {meta['params'] / 1e6:.2f} M params, {len(train_files)} train images, device {device}")

    status, nonfinite_gn = "running", 0
    t0, s0 = time.time(), start
    it = iter(loader)
    if resume_rng is not None:  # restore last, after everything that might draw from the global RNG
        torch.random.set_rng_state(resume_rng.to("cpu", torch.uint8))  # saved from a CUDA-mapped load
    model.train()
    step = start
    while step < t["steps"]:
        for gparam in opt.param_groups:
            gparam["lr"] = lr_at(step, t)
        imgs = next(it).to(device, non_blocking=True)
        cover_all, secrets_all = split_batch(imgs, n)
        cover_all = cover_all.contiguous(memory_format=mem_fmt)
        secrets_all = secrets_all.contiguous(memory_format=mem_fmt)
        q_all = torch.randint(t["q_lo"], t["q_hi"] + 1, (cover_all.shape[0],), generator=qgen).to(device)
        # gradient accumulation over micro-batches: every loss term is a batch mean (or a
        # per-sample sum averaged over the batch), so weighting each chunk by its share of the
        # batch reproduces the full-batch gradient; GroupNorm is per sample.
        chunks = max(1, int(t.get("micro_batches", 1)))
        a = curriculum(step, t.get("curriculum", {}))
        if hasattr(loss_fn, "cover_scale"):
            loss_fn.cover_scale = a
        opt.zero_grad(set_to_none=True)
        acc_terms: Dict[str, float] = {}
        bad = False
        for cover, secrets, q in zip(cover_all.chunk(chunks), secrets_all.chunk(chunks), q_all.chunk(chunks)):
            wgt = cover.shape[0] / cover_all.shape[0]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                stego, aux = model.hide(cover, secrets)
            stego = stego.float()
            clean_in = quantize_8bit(stego)
            if a == 0.0:  # curriculum hold: float stego, no channel (same for every method)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    rec_d = {"clean": model.reveal(stego).float()}
            elif t.get("jpeg_in_loop", True):
                jpeg_in = diff_jpeg(stego, q, t.get("jpeg_round", "cubic"))
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    rec = model.reveal(torch.cat([clean_in, jpeg_in], 0)).float()
                rec_d = {"clean": rec[: cover.shape[0]], "jpeg": rec[cover.shape[0]:]}
            else:  # ablation: no channel in the loop, 8-bit quantisation only
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    rec_d = {"clean": model.reveal(clean_in).float()}
            aux = {k: ([a.float() for a in val] if isinstance(val, list) else val) for k, val in aux.items()}
            terms = loss_fn(cover, secrets, stego, aux, rec_d)
            if not torch.isfinite(terms["total"]):
                bad = True
                break
            (terms["total"] * wgt).backward()
            for k, val in terms.items():
                acc_terms[k] = acc_terms.get(k, 0.0) + float(val.detach()) * wgt
        if bad:
            status = "killed_nan"
            log(f"{run}: non-finite loss at step {step}; killed")
            break
        loss = torch.tensor(acc_terms["total"])
        terms = {k: torch.tensor(val) for k, val in acc_terms.items()}
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), t.get("clip", 1.0))
        # divergence: clipping keeps the loss finite while the gradient norm is not, so the
        # non-finite-loss rule never fires (DeepMIH-style N=2 s1, 25 Sep); k consecutive
        # non-finite gradient norms kill the run before the parameters are updated again
        nonfinite_gn = nonfinite_gn + 1 if not torch.isfinite(gn) else 0
        if nonfinite_gn >= int(t.get("kill_nonfinite_grad", 20)):
            status = "killed_diverged"
            log(f"{run}: gradient norm non-finite for {nonfinite_gn} consecutive steps at step {step}; killed")
            break
        opt.step()
        step += 1

        if step % t.get("log_every", 100) == 0:
            rate = (step - s0) / max(1e-6, time.time() - t0)
            log(f"{run} step {step}/{t['steps']} loss {loss.item():.5f} gn {float(gn):.3f} "
                f"lr {opt.param_groups[0]['lr']:.2e} {rate:.2f} it/s")

        if step % v["every"] == 0 or step == t["steps"]:
            vm = validate(model, vset, n, device, v["jpeg_q"], v.get("batch", 16))
            score = composite(vm, cfg["select"]["weights"], cfg["select"].get("stego_cap", 45.0))
            improved = score > best
            if improved:
                best, since_best = score, 0
                atomic_torch_save(os.path.join(ckpt_dir, "best.pt"), {"model": model.state_dict(), "step": step,
                                                                      "score": score, "config_hash": chash})
            else:
                since_best += 1
            rec_line = {"step": step, "time": time.time(), "score": score, "best": best, "improved": improved,
                        "lr": opt.param_groups[0]["lr"], "loss": float(loss.item()),
                        **{k: float(val.item()) for k, val in terms.items()}, **vm}
            history.append(rec_line)
            atomic_torch_save(last, {"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                                     "best": best, "since_best": since_best, "history": history,
                                     "torch_rng": torch.random.get_rng_state(), "config_hash": chash})
            save_json(os.path.join(out_dir, "history.json"), history)
            rate = (step - s0) / max(1e-6, time.time() - t0)
            save_json(os.path.join(out_dir, "status.json"), {
                "run": run, "status": status, "step": step, "steps": t["steps"], "it_per_s": rate,
                "eta_h": (t["steps"] - step) / max(rate, 1e-6) / 3600, "val": vm, "score": score, "best": best,
                "since_best": since_best, "time": time.time()})
            log(f"{run} VAL step {step}: stego {vm['stego_psnr']:.2f} rec(png) {vm['rec_psnr_png']:.2f} "
                f"rec(jpeg{v['jpeg_q']}) {vm['rec_psnr_jpeg']:.2f} S {score:.3f} best {best:.3f}")
            push_dir(f"r/{run}", out_dir)
            if os.environ.get("TRACKE_SIMULATE_PREEMPT_AT") == str(step):  # test hook: die like a pre-empted job
                return 99
            if since_best >= v.get("patience_evals", 10**9):
                status = "stopped_patience"
                log(f"{run}: no improvement for {since_best} validations; stopped")
                break

    if status == "running":
        status = "finished"
    atomic_torch_save(final, {"model": model.state_dict(), "step": step,
                              "config_hash": chash, "status": status})
    save_json(os.path.join(out_dir, "status.json"), {"run": run, "status": status, "step": step,
                                                     "steps": t["steps"], "best": best, "time": time.time(),
                })
    push_dir(f"r/{run}", out_dir)
    return EXIT_NAN if status in ("killed_nan", "killed_diverged") else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
