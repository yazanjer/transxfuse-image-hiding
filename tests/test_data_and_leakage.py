import os
import shutil

import torch

from transxfuse.data import EvalSet, RandomCropDataset, make_groups, read_split, split_batch
from transxfuse.leakage import leakage_report
from transxfuse.train import EpochBatchSampler


def test_splits_are_disjoint_and_leakage_clean(data_dir):
    sp = {k: read_split(data_dir, k) for k in ("train", "val", "coco", "div2k")}
    names = [set(v) for v in sp.values()]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not names[i] & names[j]
    assert leakage_report(sp, workers=2)["clean"]


def test_leakage_guard_detects_planted_duplicate(data_dir, tmp_path):
    val = read_split(data_dir, "val")
    planted = str(tmp_path / "copy_of_val.png")
    shutil.copy(val[0], planted)
    rep = leakage_report({"train": read_split(data_dir, "train") + [planted], "val": val}, workers=2)
    assert rep["pairs"]["train|val"]["exact"] == 1 and not rep["clean"]


def test_crop_is_deterministic_per_item(data_dir):
    ds = RandomCropDataset(read_split(data_dir, "train"), 64, seed=3)
    assert torch.equal(ds[5], ds[5])
    assert not torch.equal(ds[5], ds[len(ds) + 5])  # same image, next epoch, new crop


def test_sampler_resumes_exactly():
    full = EpochBatchSampler(20, 4, seed=1)
    it = iter(full)
    seq = [next(it) for _ in range(12)]  # crosses two epoch boundaries (5 batches/epoch)
    it2 = iter(EpochBatchSampler(20, 4, seed=1, start_step=7))
    assert [next(it2) for _ in range(5)] == seq[7:12]
    assert max(seq[5]) >= 20  # second epoch is encoded in the index


def test_split_batch_and_groups(data_dir):
    x = torch.randint(0, 256, (8, 3, 16, 16), dtype=torch.uint8)
    c, s = split_batch(x, 3)
    assert c.shape == (2, 3, 16, 16) and s.shape == (2, 9, 16, 16)
    assert make_groups(8) == [[0, 1, 2, 3], [4, 5, 6, 7]]
    cyc = make_groups(6, 6)
    for role in range(4):
        assert sorted(g[role] for g in cyc) == list(range(6))
    es = EvalSet("div2k", read_split(data_dir, "div2k"), 64, 6)
    covers = [g[0] for g in es.groups]
    for n in (1, 2, 3):  # covers do not depend on N
        got = []
        for idx, c, s in es.batches(n, 4, "cpu"):
            got += idx
            assert s.shape[1] == 3 * n
        assert got == list(range(6))
    assert covers == list(range(6))
