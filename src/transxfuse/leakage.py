"""Train/val/test leakage guard: exact duplicates (SHA-1 of decoded pixels) and
near-duplicates (64-bit difference hash, Hamming distance <= ``max_dist``)."""
from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image


def fingerprints(path: str) -> Tuple[str, int]:
    with Image.open(path) as im:
        im = im.convert("RGB")
        sha = hashlib.sha1(im.tobytes()).hexdigest()
        g = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return sha, int(sum(1 << i for i, b in enumerate(bits) if b))


def _all(paths: Sequence[str], workers: int) -> List[Tuple[str, int]]:
    with ThreadPoolExecutor(max(1, workers)) as ex:
        return list(ex.map(fingerprints, paths, chunksize=64))


def leakage_report(splits: Dict[str, Sequence[str]], max_dist: int = 2, workers: int = 16,
                   full: bool = False) -> Dict:
    """Pairwise report between all named splits. Near-duplicate search is exact over
    the 64-bit hashes via 4 x 16-bit bands (pigeonhole: distance <= 3 shares a band)."""
    fp = {k: _all(v, workers) for k, v in splits.items()}
    names = list(splits)
    report: Dict = {"max_dist": max_dist, "pairs": {}}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            sha_b = {s: p for (s, _), p in zip(fp[b], splits[b])}
            exact = [(p, sha_b[s]) for (s, _), p in zip(fp[a], splits[a]) if s in sha_b]
            bands: Dict[Tuple[int, int], List[int]] = {}
            for idx, (_, h) in enumerate(fp[b]):
                for k in range(4):
                    bands.setdefault((k, (h >> (16 * k)) & 0xFFFF), []).append(idx)
            near = []
            for ia, (_, ha) in enumerate(fp[a]):
                seen = set()
                for k in range(4):
                    for ib in bands.get((k, (ha >> (16 * k)) & 0xFFFF), []):
                        if ib in seen:
                            continue
                        seen.add(ib)
                        if bin(ha ^ fp[b][ib][1]).count("1") <= max_dist:
                            near.append((splits[a][ia], splits[b][ib]))
            report["pairs"][f"{a}|{b}"] = {"exact": len(exact), "near": len(near),
                                           "exact_examples": exact[:20], "near_examples": near[:20]}
            if full:
                report.setdefault("offenders", {})[f"{a}|{b}"] = exact + near
    report["clean"] = all(v["exact"] == 0 and v["near"] == 0 for v in report["pairs"].values())
    return report
