"""Config loading, seeding, environment capture, result pushing."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import yaml

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# --------------------------------------------------------------------------- #
# Config: YAML with single inheritance (``inherit: base.yaml``) and dotted overrides
# --------------------------------------------------------------------------- #
def _merge(a: Dict, b: Dict) -> Dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str, overrides: Sequence[str] = ()) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        cfg = _merge(load_config(os.path.join(os.path.dirname(path), parent)), cfg)
    for ov in overrides:
        key, _, raw = ov.partition("=")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return cfg


def config_hash(cfg: Dict) -> str:
    """Hash of everything that affects training (run name and bookkeeping keys excluded)."""
    c = {k: v for k, v in cfg.items() if k not in ("run", "notes", "eval")}
    return hashlib.sha256(json.dumps(c, sort_keys=True, default=str).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# Determinism and environment
# --------------------------------------------------------------------------- #
def seed_everything(seed: int, deterministic: bool = True, cudnn_benchmark: bool = False) -> None:
    """Seeds every RNG. ``deterministic`` forces deterministic kernels (slow on A100);
    with ``deterministic=False`` and ``cudnn_benchmark=True`` cuDNN autotunes its
    convolution algorithms, so runs are reproducible only up to floating-point
    reduction order (data order, initialisation and augmentation stay seed-determined)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if not deterministic:
        torch.backends.cudnn.benchmark = bool(cudnn_benchmark)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        # warn_only: a few upsampling backward kernels have no deterministic CUDA
        # implementation; they are logged rather than silently replaced.
        torch.use_deterministic_algorithms(True, warn_only=True)


def git_commit() -> Optional[str]:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_DIR, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return os.environ.get("GIT_COMMIT")


def env_info() -> Dict[str, Any]:
    info = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
            "numpy": np.__version__, "commit": git_commit(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    for mod in ("PIL", "lpips", "pytorch_msssim"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except Exception:
            info[mod] = None
    return info


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())}] {msg}", flush=True)


def save_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(tmp, path)


def atomic_torch_save(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def push_dir(branch: str, src_dir: str, max_mb: float = 50.0) -> bool:
    """Kept as a hook at the end of each stage: outputs stay in ``src_dir`` on the local disk."""
    return True
