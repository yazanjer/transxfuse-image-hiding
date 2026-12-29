"""Build the data set once, before training.

  python scripts/prepare_data.py --out /workspace/data [--train-count 100000] [--val-count 512]

Training source, pre-declared priority (the first one that is accessible is used and
recorded in data_manifest.json; the paper reports which):
  1. hf:ILSVRC/imagenet-1k        (full-resolution ImageNet-1k train; gated, needs HF_TOKEN
                                   with the licence accepted)
  2. coco:train2017               (public, 118k images; disjoint from the COCO val2017 test set)
Training/validation images are stored with the short side reduced to at most 384 px
(bicubic, JPEG quality 95), which bounds the pack size; random 256-px crops then span
[256, short side]. Test images are kept exactly as distributed.
Test sets: COCO val2017 (first 4000 files, sorted) and DIV2K valid HR (0801-0900).
Leakage guard: exact and near duplicates between train and {val, coco, div2k}, and
between val and the test sets, are removed from train/val and the counts recorded.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import shutil
import subprocess
import sys
import time
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from transxfuse.leakage import leakage_report  # noqa: E402

SEED = 20260925
COCO_VAL = "http://images.cocodataset.org/zips/val2017.zip"
COCO_TRAIN = "http://images.cocodataset.org/zips/train2017.zip"
DIV2K_VALID = ["https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip",
               "https://huggingface.co/datasets/eugenesiow/Div2k/resolve/main/data/DIV2K_valid_HR.zip"]
EXTS = (".jpg", ".jpeg", ".png", ".JPEG")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())}] {msg}", flush=True)


def download(urls, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    urls = [urls] if isinstance(urls, str) else urls
    for u in urls:
        log(f"downloading {u}")
        r = subprocess.run(["curl", "-fL", "--retry", "5", "--retry-delay", "5", "-o", dest + ".part", u])
        if r.returncode == 0:
            os.replace(dest + ".part", dest)
            return dest
        log(f"failed ({r.returncode}): {u}")
    raise RuntimeError(f"all mirrors failed for {dest}")


def unzip(zpath, out_dir, member_filter=None):
    with zipfile.ZipFile(zpath) as z:
        for m in z.namelist():
            if m.endswith("/") or not m.endswith(EXTS):
                continue
            if member_filter and not member_filter(m):
                continue
            dst = os.path.join(out_dir, os.path.basename(m))
            if not os.path.exists(dst):
                with z.open(m) as src, open(dst + ".tmp", "wb") as fh:
                    shutil.copyfileobj(src, fh)
                os.replace(dst + ".tmp", dst)


def listdir_images(d):
    return sorted(f for f in os.listdir(d) if f.endswith(EXTS))


# --------------------------------------------------------------------------- #
# Training sources
# --------------------------------------------------------------------------- #
def hf_accessible(repo: str) -> bool:
    try:
        from huggingface_hub import HfApi

        files = HfApi(token=os.environ.get("HF_TOKEN") or None).list_repo_files(repo, repo_type="dataset")
        return any(f.endswith(".parquet") for f in files)
    except Exception as err:
        log(f"hf:{repo} not accessible: {type(err).__name__}: {str(err)[:160]}")
        return False


def hf_images(repo: str, need: int, out_dir: str, split_prefixes=("data/train",)) -> int:
    """Download seeded-shuffled parquet shards until ``need`` images are written (bytes unchanged)."""
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq

    token = os.environ.get("HF_TOKEN") or None
    files = sorted(f for f in HfApi(token=token).list_repo_files(repo, repo_type="dataset")
                   if f.endswith(".parquet") and (not split_prefixes or f.startswith(split_prefixes)))
    if not files:
        raise RuntimeError(f"no parquet shards under {split_prefixes} in {repo}")
    random.Random(SEED).shuffle(files)
    written = len(listdir_images(out_dir))
    for f in files:
        if written >= need:
            break
        local = hf_hub_download(repo, f, repo_type="dataset", token=token)
        table = pq.read_table(local)
        col = next(c for c in table.column_names if c in ("image", "img", "jpg"))
        imgs = table.column(col).to_pylist()
        stem = hashlib.sha1(f.encode()).hexdigest()[:8]
        for i, rec in enumerate(imgs):
            if written >= need:
                break
            data = rec["bytes"] if isinstance(rec, dict) else rec
            ext = ".png" if data[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg"
            dst = os.path.join(out_dir, f"{stem}_{i:05d}{ext}")
            if not os.path.exists(dst):
                with open(dst, "wb") as fh:
                    fh.write(data)
                written += 1
        os.remove(local)
        log(f"{repo}: {written}/{need} images")
    return written


def build_train_pool(args, pool_dir) -> str:
    need = args.train_count + args.val_count + args.margin
    os.makedirs(pool_dir, exist_ok=True)
    order = args.sources.split(",")
    for src in order:
        if src == "hf:ILSVRC/imagenet-1k" and hf_accessible("ILSVRC/imagenet-1k"):
            hf_images("ILSVRC/imagenet-1k", need, pool_dir, ("data/train",))
            return src
        if src == "coco:train2017":
            z = download(COCO_TRAIN, os.path.join(args.tmp, "train2017.zip"))
            unzip(z, pool_dir)
            os.remove(z)
            return src
    raise RuntimeError("no training source accessible")


def _shrink(args):
    path, max_short = args
    from PIL import Image

    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            if min(w, h) <= max_short:
                return 0
            s = max_short / min(w, h)
            im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
        tmp = path + ".tmp"
        im.save(tmp, format="PNG" if path.lower().endswith(".png") else "JPEG", quality=95)
        os.replace(tmp, path)
        return 1
    except Exception as err:  # unreadable file: drop it from the pool, recorded in the log
        log(f"removing unreadable {os.path.basename(path)}: {type(err).__name__}")
        os.remove(path)
        return -1


def shrink_pool(pool_dir, max_short, workers):
    from concurrent.futures import ProcessPoolExecutor

    files = [os.path.join(pool_dir, f) for f in listdir_images(pool_dir)]
    with ProcessPoolExecutor(max(1, workers)) as ex:
        res = list(ex.map(_shrink, [(f, max_short) for f in files], chunksize=256))
    log(f"pool: {len(files)} files, {res.count(1)} resized to short side {max_short}, {res.count(-1)} unreadable removed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/workspace/data")
    ap.add_argument("--tmp", default="/workspace/tmp")
    ap.add_argument("--train-count", type=int, default=100_000)
    ap.add_argument("--val-count", type=int, default=512)
    ap.add_argument("--margin", type=int, default=2_000)
    ap.add_argument("--sources", default="coco:train2017")  # ImageNet path kept for re-use
    ap.add_argument("--max-short", type=int, default=384)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    if args.probe:
        for r in ("ILSVRC/imagenet-1k",):
            print(r, hf_accessible(r))
        return 0
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.tmp, exist_ok=True)
    manifest_path = os.path.join(args.out, "data_manifest.json")
    if os.path.exists(manifest_path):
        log("data_manifest.json exists; nothing to do")
        return 0

    for sub in ("coco_val2017", "div2k_valid", "pool", "splits"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    coco_dir, div_dir = os.path.join(args.out, "coco_val2017"), os.path.join(args.out, "div2k_valid")
    if len(listdir_images(coco_dir)) < 5000:
        unzip(download(COCO_VAL, os.path.join(args.tmp, "val2017.zip")), coco_dir)
    if len(listdir_images(div_dir)) < 100:
        unzip(download(DIV2K_VALID, os.path.join(args.tmp, "DIV2K_valid_HR.zip")), div_dir)
    source = build_train_pool(args, os.path.join(args.out, "pool"))
    shrink_pool(os.path.join(args.out, "pool"), args.max_short, args.workers)

    pool = listdir_images(os.path.join(args.out, "pool"))
    rng = random.Random(SEED)
    rng.shuffle(pool)
    val = pool[: args.val_count]
    train = pool[args.val_count: args.val_count + args.train_count + args.margin]
    coco = listdir_images(coco_dir)[:4000]
    div2k = listdir_images(div_dir)

    P = lambda sub, names: [os.path.join(args.out, sub, n) for n in names]  # noqa: E731
    log("leakage check (exact + near duplicates)")
    rep = leakage_report({"train": P("pool", train), "val": P("pool", val),
                          "coco": P("coco_val2017", coco), "div2k": P("div2k_valid", div2k)},
                         max_dist=2, workers=args.workers, full=True)
    offenders = rep.pop("offenders", {})
    # anything in train that matches val or a test set leaves train; anything in val that
    # matches a test set leaves val; duplicates inside the test sets are only reported
    bad_train = {os.path.basename(pa) for key in ("train|val", "train|coco", "train|div2k") for pa, _ in offenders.get(key, [])}
    bad_val = {os.path.basename(pa) for key in ("val|coco", "val|div2k") for pa, _ in offenders.get(key, [])}
    val = [n for n in val if n not in bad_val]
    train = [n for n in train if n not in bad_train][: args.train_count]

    def write_split(name, sub, names):
        with open(os.path.join(args.out, "splits", f"{name}.txt"), "w") as fh:
            fh.writelines(f"{sub}/{n}\n" for n in names)

    write_split("train", "pool", train)
    write_split("val", "pool", val)
    write_split("coco", "coco_val2017", coco)
    write_split("div2k", "div2k_valid", div2k)
    manifest = {"created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seed": SEED,
                "train_source": source, "train_max_short_side": args.max_short,
                "counts": {"train": len(train), "val": len(val), "coco": len(coco), "div2k": len(div2k)},
                "removed": {"train": len(bad_train), "val": len(bad_val)},
                "leakage_report": rep,
                "split_sha1": {k: hashlib.sha1(open(os.path.join(args.out, "splits", f"{k}.txt"), "rb").read()).hexdigest()
                               for k in ("train", "val", "coco", "div2k")}}
    with open(manifest_path, "w") as fh:
        json.dump(manifest, fh, indent=1)
    log(f"done: {manifest['counts']} removed {manifest['removed']} source {source}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
