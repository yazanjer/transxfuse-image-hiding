import json
import os

import pytest
import torch

from conftest import CONFIGS, TINY, TXF_TINY
from transxfuse import evaluate, train


def _run(cfg, extra, env):
    model = TXF_TINY if ("txf" in cfg or "abl" in cfg) else []
    return train.main([os.path.join(CONFIGS, cfg)] + TINY + model + extra)


def test_train_resume_and_evaluate(run_env):
    ov = ["train.steps=4", "seed=0"]
    assert _run("e1_txf_n2.yaml", ov, run_env) == 0
    out = run_env / "out" / "e1_txf_n2-s0"
    hist = json.load(open(out / "history.json"))
    assert [h["step"] for h in hist] == [2, 4]
    assert (run_env / "ckpt" / "e1_txf_n2-s0" / "best.pt").exists()
    # a changed config never resumes (or skips) another configuration's checkpoint
    assert _run("e1_txf_n2.yaml", ["train.steps=6", "seed=0"], run_env) == 2  # config hash differs -> refused
    assert evaluate.main([os.path.join(CONFIGS, "e1_txf_n2.yaml")] + TINY + TXF_TINY + ov) == 0
    summ = json.load(open(out / "eval" / "summary.json"))
    assert set(summ["checkpoints"]) == {"best", "final"}
    keys = summ["checkpoints"]["final"]["summary"]
    assert {"coco|png", "coco|jpeg75", "div2k|png", "div2k|jpeg75"} <= set(keys)
    assert keys["coco|png"]["n"] == 4 and keys["div2k|png"]["n"] == 3


def test_preempted_run_resumes_on_the_same_trajectory(run_env, tmp_path, monkeypatch):
    ov = ["train.steps=4", "seed=1", "model.blocks=2"]
    assert _run("e1_hinet_n1.yaml", ov, run_env) == 0
    ref = json.load(open(run_env / "out" / "e1_hinet_n1-s1" / "history.json"))
    monkeypatch.setenv("OUT_DIR", str(tmp_path / "o2"))
    monkeypatch.setenv("CKPT_DIR", str(tmp_path / "c2"))
    monkeypatch.setenv("TRACKE_SIMULATE_PREEMPT_AT", "2")
    assert _run("e1_hinet_n1.yaml", ov, run_env) == 99
    monkeypatch.delenv("TRACKE_SIMULATE_PREEMPT_AT")
    assert _run("e1_hinet_n1.yaml", ov, run_env) == 0
    got = json.load(open(tmp_path / "o2" / "e1_hinet_n1-s1" / "history.json"))
    assert [h["step"] for h in got] == [2, 4]
    for a, b in zip(ref, got):
        assert a["loss"] == pytest.approx(b["loss"], rel=1e-5) and a["score"] == pytest.approx(b["score"], rel=1e-5)


@pytest.mark.parametrize("cfg,extra", [("e1_deepmih_n3.yaml", ["model.blocks=2"]), ("e1_abl_nojpeg.yaml", []),
                                       ("e1_abl_nocnn.yaml", [])])
def test_other_rows_run(run_env, cfg, extra):
    assert _run(cfg, ["train.steps=2"] + extra, run_env) == 0


def test_determinism_same_seed_same_losses(run_env, tmp_path, monkeypatch):
    ov = ["train.steps=2", "seed=5"]
    _run("e1_txf_n1.yaml", ov, run_env)
    a = json.load(open(run_env / "out" / "e1_txf_n1-s5" / "history.json"))
    monkeypatch.setenv("OUT_DIR", str(tmp_path / "out2"))
    monkeypatch.setenv("CKPT_DIR", str(tmp_path / "ckpt2"))
    _run("e1_txf_n1.yaml", ov, run_env)
    b = json.load(open(tmp_path / "out2" / "e1_txf_n1-s5" / "history.json"))
    assert a[-1]["loss"] == b[-1]["loss"] and a[-1]["stego_psnr"] == b[-1]["stego_psnr"]


def test_micro_batches_reproduce_full_batch_update(run_env, tmp_path, monkeypatch):
    ov = ["train.steps=2", "seed=7", "train.batch=4"]
    _run("e1_txf_n1.yaml", ov, run_env)
    a = json.load(open(run_env / "out" / "e1_txf_n1-s7" / "history.json"))
    monkeypatch.setenv("OUT_DIR", str(tmp_path / "o3"))
    monkeypatch.setenv("CKPT_DIR", str(tmp_path / "c3"))
    _run("e1_txf_n1.yaml", ov + ["train.micro_batches=2", "channels_last=true"], run_env)
    b = json.load(open(tmp_path / "o3" / "e1_txf_n1-s7" / "history.json"))
    assert a[-1]["loss"] == pytest.approx(b[-1]["loss"], rel=2e-3)
    assert a[-1]["stego_psnr"] == pytest.approx(b[-1]["stego_psnr"], abs=0.05)


def test_nonfinite_gradient_norm_kills_run(run_env, monkeypatch):
    """Clipping keeps the loss finite while the gradient norm is infinite; the run must stop."""
    real = torch.nn.utils.clip_grad_norm_
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_",
                        lambda params, max_norm: real(params, max_norm) * float("inf"))
    ov = ["train.steps=6", "seed=3", "model.blocks=2", "train.kill_nonfinite_grad=2"]
    assert _run("e1_hinet_n1.yaml", ov, run_env) == train.EXIT_NAN
    st = json.load(open(run_env / "out" / "e1_hinet_n1-s3" / "status.json"))
    assert st["status"] == "killed_diverged" and st["step"] == 1
