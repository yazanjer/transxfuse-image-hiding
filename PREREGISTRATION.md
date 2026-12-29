# E-I pre-registration (frozen before the first GPU launch)

Everything below is fixed before any training run starts. Items marked **[pilot]** are
fixed by the pilot described in §3–§4, *on the validation split only*, and are recorded
in this file (with the pilot's commit) before the main runs launch. Any later change is
listed in §9 with its reason and date, and the paper reports it.

## 1. Question and targets

Does a CNN–Swin dual-branch hiding network with bidirectional cross-attention fusion and
gated secret injection (TransXFuse) reach the proposal's targets — stego PSNR ≥ 42 dB and
secret-recovery PSNR ≥ 39 dB for up to N = 3 hidden images — and does it beat HiNet and a
DeepMIH-style multi-image method retrained under the identical recipe? The targets are
hypotheses. Success tiers and Gate 1 are as in the research plan and are evaluated
exactly as defined there.

## 2. Data (fixed)

* Training: 100,000 images from COCO train2017, seeded selection (seed 20260925), stored
  with the short side reduced to at most 384 px. The research plan named an ImageNet subset; the
  authors chose COCO train2017 on 25 Sep 2026 because ImageNet-1k is gated on the only
  available mirror. COCO train2017 is disjoint from the COCO val2017 test set; the
  leakage guard below checks this at the pixel level.
* Validation (checkpoint selection, lr pilot): 512 held-out images from the same source,
  128 fixed groups of four.
* Test (final evaluation only): COCO val2017, first 4,000 files in sorted order (1,000
  groups of four); DIV2K valid HR (100 groups, cyclic). Centre square crop, bicubic
  resize to 256 × 256.
* Leakage guard: exact (pixel SHA-1) and near (dHash, Hamming ≤ 2) duplicates between
  train and {val, test}, and between val and test, are removed from train/val before any
  run; counts are recorded in `data_manifest.json`.

## 3. Recipe (identical for every method)

256 × 256 random square crops (side log-uniform in [256, short side], resized to 256; h-flip);
16 covers per step; each method receives both channel paths every step — 8-bit
quantisation (straight-through) and differentiable JPEG with per-sample Q ~ U{50…95}
(cubic rounding surrogate; forward model checked against libjpeg, ≥ 38 dB agreement in
the test suite); recovery terms averaged over the two paths. AdamW (β = 0.9, 0.999,
ε = 1e-8, weight decay 1e-4), 1,000-step linear warm-up, cosine decay to lr/100, gradient
clipping at norm 1.0, bf16 autocast, channels-last tensors, cuDNN autotuning with TF32
(so runs repeat only up to floating-point reduction order; data order, initialisation and
augmentation are seed-determined), exact gradient accumulation where one pass of 16 covers
does not fit in 80 GB (DeepMIH-style: 2 micro-batches at N = 2, 4 at N = 3).

Each method keeps its own objective (TransXFuse: proposal §3.2; HiNet: guide 1, recon 5,
low-frequency 1; DeepMIH-style: guide 1, recon 2, low-frequency 1, importance map 1).

**Warm-up curriculum** (all methods): for the first 1,000 steps the reveal network receives
the float stego image (no quantisation, no JPEG); over the next 2,000 steps the 8-bit and
JPEG paths are blended in. For TransXFuse the objective is blended from MSE on cover and
secrets to the proposal objective over the same schedule (§9).

**[pilot] Learning rate** from {1e-4, 3e-4}: 4,000-step runs (seed 0) of TransXFuse N = 1
and HiNet N = 1; the lr with the higher validation composite S at step 4,000 is used for all
of that method's runs (tie within 0.10 → the lower lr); if an lr diverges the other is used.
DeepMIH-style uses HiNet's lr (same invertible block family and optimiser).

## 4. Budget

**Step budget: 10,000 steps for every run** (fixed from the throughput probe, A100-SXM4-80GB,
25 Sep 2026: TransXFuse 1.79 it/s at N = 1 and 1.72 at N = 3; HiNet 0.82; DeepMIH-style
0.34 at N = 2 and 0.20 at N = 3). The grid in §5 then needs about 99 GPU-hours. Early
stopping only by the kill rule in §6.

## 5. Runs

| rows | method | N | seeds |
|---|---|---|---|
| main | TransXFuse | 1, 2, 3 | 0, 1, 2 |
| main | HiNet | 1 | 0, 1, 2 |
| main | DeepMIH-style | 2, 3 | 0, 1, 2 |
| ablation | TransXFuse −Swin, −CNN, −cross-attention (concat fusion), −gate, −JPEG in loop | 1 | 0 |

Ablations are contrasted with TransXFuse N = 1 **seed 0** (same seed). Headline numbers
are means over three seeds with t-based 95 % CIs; paired comparisons use the per-image
rows (Wilcoxon signed-rank, bootstrap CI of the mean difference, d_z).

## 6. Checkpoint rule and kill rules

Validation every 1,000 steps: stego PSNR (8-bit PNG) and mean recovery PSNR after 8-bit
PNG and after real JPEG Q = 75. Composite S = 0.5·min(stego, 45 dB) + 0.25·rec_png +
0.25·rec_jpeg75 (the cap stops an unmodified cover, which scores 100 dB, from being the
best checkpoint).
The checkpoint with the highest S is "best"; the final checkpoint is always evaluated and
reported too. A run stops early if S has not improved for 10 consecutive validations
(status `stopped_patience`) or on a non-finite loss (status `killed_nan`); both are
reported, never dropped. Jobs idle for max(20 min, 2.5 × validation interval) are killed
and the run resumes bit-identically from its last checkpoint (tested).

## 7. Test protocol

Once per run, after training: COCO and DIV2K groups, channels {PNG, JPEG 90, 75, 50}
(Pillow/libjpeg, 4:2:0). Clean and channel numbers are separate columns, never blended.
Per-image rows keyed by (set, group, cover, secrets). Metrics on 8-bit images: PSNR,
SSIM (11 × 11 Gaussian, σ = 1.5), LPIPS (AlexNet v0.1), stego ℓ∞ in grey levels.

## 8. Reporting

Missed targets are reported as missed; the paper's claims, abstract and title follow the
measured tier (research plan). Cited-literature numbers appear only in a separate table.

## 9. Infrastructure note and deviations

Data are built once and distributed as a checksummed pack (built by
`scripts/prepare_data.py`). Every machine
verifies each part's SHA-256 before use. This changes where the bytes live, not what
they are.

### Changes made during the pilot, before any main run (25 Sep 2026)

1. *Trivial solution.* The first TransXFuse lr pilot stayed at stego = cover (100 dB) with
   recovery at the mean-image level (11 dB) through 1,000 steps. CPU reproduction isolated
   the cause: the proposal's cover terms with a non-vanishing gradient at r = 0 (ℓ1, ℓ∞,
   MS-SSIM) hold the zero-initialised residual at zero, and the JPEG path erases any small
   residual, so the reveal network collapses to predicting the mean image. Fix: the warm-up
   curriculum in §3. The superseded pilot (branch `r/pilot_lr_txf_1e4-s0`, commit 33544ce)
   is kept.
2. *Selection rule.* The stego-PSNR cap in §6 was added because the uncapped composite
   ranked that trivial solution above any real one.
3. *Throughput.* cuDNN autotuning, TF32 and channels-last (+16 % for TransXFuse), and
   exact gradient accumulation for DeepMIH-style, which does not fit 16 covers in 80 GB.
4. *lr pilot* rerun for TransXFuse and HiNet under the final recipe; the earlier pilots
   (deterministic kernels, no curriculum) are superseded. DeepMIH-style inherits HiNet's lr.

### lr pilot 2 result (25 Sep 2026, commit 26064c3, seed 0, 4,000 steps)

| method | lr | stego | rec (PNG) | rec (JPEG 75) | S at 4,000 |
|---|---|---|---|---|---|
| TransXFuse N = 1 | 1e-4 | 33.53 | 24.69 | 18.18 | 27.48 |
| TransXFuse N = 1 | **3e-4** | 34.54 | 28.84 | 17.30 | **28.81** |
| HiNet N = 1 | 1e-4 | 27.08 | 34.15 | 25.35 | 28.41 |
| HiNet N = 1 | **3e-4** | 28.58 | 37.74 | 25.92 | **30.20** |

By the rule in §3, lr = 3e-4 (cosine to 3e-6) for every run of every method; DeepMIH-style
inherits HiNet's. Result branches `r/pilot2_lr_*-s0`. These are pilot numbers on the 511-image
validation split and are not reported as results.

### Deviations after the main launch

1. *Relaunch for weight archiving (25 Sep, 18:20-19:20 UTC).* All six jobs were relaunched to add
   the weight-archiving step (commit afbadcc). Resuming failed once on GPU (the saved RNG state was
   restored as a CUDA tensor); five lanes crashed, were fixed (commit 060bbcd) and resumed from
   their last checkpoint, losing at most 1,000 steps each, which were retrained. Runs are
   reproducible only up to floating-point reduction order in any case (cuDNN autotuning, §4).
2. *Scheduling.* HiNet seeds 1 and 2 moved from an A100 to the H100; configuration and
   step budget are unchanged.
3. *DeepMIH-style N = 2, seed 1 diverged.* Validation composite 23.49 at step 1,000; the gradient
   norm was non-finite from step 1,200 onwards and the composite was 4.86 at step 2,000. The
   non-finite-loss rule of §6 did not fire because gradient clipping kept the loss finite. The
   run was stopped by hand at step ~2,800 (23:05 UTC) and is reported as diverged, not dropped.
   For any later run, 20 consecutive non-finite gradient norms stop the run with status
   `killed_diverged`. Whether this seed is rerun is an open decision, recorded when taken.
4. *Host failure.* The machine running DeepMIH-style N = 3 seed 1 failed at about 19:07 UTC
   (step ~3,400; every later item exited within minutes, consistent with a GPU/host fault) and
   its host could not be restarted, so the checkpoint was unreachable. DeepMIH-style N = 3 seed 1
   was rerun from step 0 on an H100 and TransXFuse N = 2 seed 1 on an A100 (commit 058771e),
   with the same configuration and step budget.
