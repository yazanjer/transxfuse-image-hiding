"""Datasets.

Layout under ``DATA_DIR`` (built once on the shared network volume by
``scripts/prepare_data.py``; every path list is a committed-format manifest):

  train/         training images (ImageNet subset; source recorded in data_manifest.json)
  val/           held-out images from the same source, used for checkpoint selection only
  coco_val2017/  COCO 2017 validation images   (test)
  div2k_valid/   DIV2K validation HR images    (test)
  splits/{train,val,coco,div2k}.txt   sorted relative file lists
  data_manifest.json                  source, counts, sha1 of each list, leakage report

Evaluation groups are fixed and independent of N: group g is [cover, s1, s2, s3];
a model hiding N secrets uses the first N secrets of every group, so all N see the
same covers.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

GROUP = 4  # cover + up to three secrets


def read_split(data_dir: str, name: str) -> List[str]:
    path = os.path.join(data_dir, "splits", f"{name}.txt")
    with open(path, encoding="utf-8") as fh:
        rel = [ln.strip() for ln in fh if ln.strip()]
    return [os.path.join(data_dir, r) for r in rel]


def list_sha1(paths: Sequence[str]) -> str:
    h = hashlib.sha1()
    for p in paths:
        h.update(os.path.basename(p).encode())
        h.update(b"\n")
    return h.hexdigest()


def load_rgb(path: str) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def center_resize(img: Image.Image, size: int) -> np.ndarray:
    """Central square crop (short side) then bicubic resize (Pillow's antialiasing reduce)."""
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    img = img.crop((left, top, left + s, top + s))
    if s != size:
        img = img.resize((size, size), Image.BICUBIC, reducing_gap=None)
    return np.asarray(img, dtype=np.uint8)


class RandomCropDataset(Dataset):
    """One random-resized square crop per item. Crop side is log-uniform in
    [max(size, min_frac * short_side), short_side]; a random horizontal flip follows.
    Randomness comes from a per-item generator seeded by (seed, epoch, index), so an
    item's crop does not depend on worker count or scheduling. Indices >= len(files)
    encode the epoch as ``epoch * len(files) + index`` (see ``train.EpochBatchSampler``)."""

    def __init__(self, files: Sequence[str], size: int, seed: int, min_frac: float = 0.35):
        self.files, self.size, self.seed, self.min_frac = list(files), size, seed, min_frac
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int) -> torch.Tensor:
        epoch, i = divmod(int(i), len(self.files))
        epoch = epoch or self.epoch
        rng = random.Random((self.seed * 1_000_003 + epoch) * 10_000_019 + i)
        img = load_rgb(self.files[i])
        w, h = img.size
        short = min(w, h)
        lo = max(min(self.size, short), int(self.min_frac * short))
        side = int(round(math.exp(rng.uniform(math.log(lo), math.log(short))))) if short > lo else short
        side = max(1, min(short, side))
        x, y = rng.randint(0, w - side), rng.randint(0, h - side)
        img = img.crop((x, y, x + side, y + side))
        if side != self.size:
            img = img.resize((self.size, self.size), Image.BICUBIC, reducing_gap=None)
        if rng.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        arr = np.asarray(img, dtype=np.uint8)
        return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def split_batch(images_u8: torch.Tensor, n_secrets: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """(B*(N+1), 3, H, W) uint8 -> cover (B,3,H,W), secrets (B,3N,H,W), floats in [0,1]."""
    x = images_u8.float().div_(255.0)
    b = x.shape[0] // (n_secrets + 1)
    x = x[: b * (n_secrets + 1)].view(b, n_secrets + 1, 3, *x.shape[-2:])
    return x[:, 0].contiguous(), x[:, 1:].reshape(b, 3 * n_secrets, *x.shape[-2:]).contiguous()


def make_groups(n_images: int, n_groups: int | None = None) -> List[List[int]]:
    """Consecutive disjoint groups of four when enough images exist, otherwise a cyclic
    scheme (cover g, secrets g + k*n/4) that keeps every image once in each role."""
    if n_groups is None:
        n_groups = n_images // GROUP
    if n_groups * GROUP <= n_images:
        return [[GROUP * g + k for k in range(GROUP)] for g in range(n_groups)]
    step = n_images // GROUP
    return [[(g + k * step) % n_images for k in range(GROUP)] for g in range(n_groups)]


class EvalSet:
    """Fixed evaluation groups, centre-cropped and resized once, cached as uint8."""

    def __init__(self, name: str, files: Sequence[str], size: int, n_groups: int | None,
                 cache_dir: str | None = None):
        self.name, self.files, self.size = name, list(files), size
        self.groups = make_groups(len(self.files), n_groups)
        cache = None
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            cache = os.path.join(cache_dir, f"{name}_{size}_{list_sha1(self.files)[:10]}.npy")
        if cache and os.path.exists(cache):
            self.images = np.load(cache)
        else:
            self.images = np.stack([center_resize(load_rgb(f), size) for f in self.files])
            if cache:
                np.save(cache, self.images)

    def keys(self) -> List[Dict]:
        return [{"set": self.name, "group": g, "cover": os.path.basename(self.files[idx[0]]),
                 "secrets": [os.path.basename(self.files[i]) for i in idx[1:]]}
                for g, idx in enumerate(self.groups)]

    def batches(self, n_secrets: int, batch: int, device):
        for start in range(0, len(self.groups), batch):
            gs = self.groups[start:start + batch]
            cov = np.stack([self.images[g[0]] for g in gs])
            sec = np.stack([np.concatenate([self.images[i] for i in g[1:1 + n_secrets]], axis=-1) for g in gs])
            c = torch.from_numpy(cov.transpose(0, 3, 1, 2).copy()).to(device).float().div_(255.0)
            s = torch.from_numpy(sec.transpose(0, 3, 1, 2).copy()).to(device).float().div_(255.0)
            yield list(range(start, start + len(gs))), c, s

    def describe(self) -> Dict:
        return {"name": self.name, "images": len(self.files), "groups": len(self.groups),
                "files_sha1": list_sha1(self.files)}


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(tmp, path)
