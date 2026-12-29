import os
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
CONFIGS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")

TXF_TINY = ["model.channels=[16,32,64,128]", "model.reveal_channels=[16,32,64,128]", "model.head_dim=16"]
TINY = ["train.size=64", "train.batch=2", "train.workers=0", "train.warmup=2", "train.log_every=1", "train.curriculum={hold: 1, ramp: 2}",
        "val.every=2", "val.groups=4", "val.batch=4", "lpips_pretrained=false", "deterministic=true",
        "eval.coco_groups=4", "eval.div2k_groups=3", "eval.batch=4", "eval.channels=[png,jpeg75]"]


def smooth_image(rng, h, w):
    base = torch.from_numpy(rng.random((1, 3, 12, 12)).astype(np.float32))
    img = F.interpolate(base, size=(h, w), mode="bicubic", align_corners=False)[0]
    img = img + 0.04 * torch.from_numpy(rng.standard_normal((3, h, w)).astype(np.float32))
    return (img.clamp(0, 1).numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8)


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    counts = {"pool": 40, "coco_val2017": 16, "div2k_valid": 6}
    lists = {}
    for sub, n in counts.items():
        os.makedirs(root / sub)
        names = []
        for i in range(n):
            h, w = int(rng.integers(72, 110)), int(rng.integers(72, 110))
            name = f"{sub}_{i:04d}.png"
            Image.fromarray(smooth_image(rng, h, w)).save(root / sub / name)
            names.append(name)
        lists[sub] = names
    os.makedirs(root / "splits")
    for split, sub, names in (("train", "pool", lists["pool"][:24]), ("val", "pool", lists["pool"][24:40]),
                              ("coco", "coco_val2017", lists["coco_val2017"]), ("div2k", "div2k_valid", lists["div2k_valid"])):
        with open(root / "splits" / f"{split}.txt", "w") as fh:
            fh.writelines(f"{sub}/{n}\n" for n in names)
    return str(root)


@pytest.fixture()
def run_env(tmp_path, data_dir, monkeypatch):
    monkeypatch.setenv("DATA_DIR", data_dir)
    monkeypatch.setenv("OUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("CKPT_DIR", str(tmp_path / "ckpt"))
    monkeypatch.setenv("NO_PUSH", "1")
    return tmp_path
