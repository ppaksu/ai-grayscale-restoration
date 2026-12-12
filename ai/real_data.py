"""Local, paired LOL-v2 Real data with a locked scene-level split."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from restoration.io import ROOT

DATA = ROOT / "data/generated/LOLv2_Real"
SEED = 20261211


@lru_cache(maxsize=1)
def split_names() -> dict[str, list[str]]:
    manifest_path = DATA / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("LOL-v2 Real is missing; run python scripts/download_lolv2.py")
    manifest = json.loads(manifest_path.read_text())
    train_items = manifest["splits"]["Train"]
    test_items = manifest["splits"]["Test"]
    train = [item["name"] for item in train_items]
    test = [item["name"] for item in test_items]
    if len(train) != 689 or len(test) != 100 or set(train) & set(test):
        raise ValueError("unexpected or overlapping LOL-v2 Real splits")
    # Multiple low-light exposures can share the same normal-light GT.
    # Split entire GT groups to prevent near-identical scenes leaking into
    # validation through different numbered input files.
    groups: dict[str, list[str]] = {}
    for item in train_items:
        groups.setdefault(item["gt_sha256"], []).append(item["name"])
    keys = sorted(groups)
    order = np.random.default_rng(SEED).permutation(len(keys))
    val_keys = {keys[int(i)] for i in order[:max(1, round(len(keys) * .10))]}
    split = {"train": sorted(name for key, names in groups.items() if key not in val_keys for name in names),
             "validation": sorted(name for key, names in groups.items() if key in val_keys for name in names),
             "test": sorted(test)}
    assert not (set(split["train"]) & set(split["validation"]))
    assert not ({item["gt_sha256"] for item in train_items} & {item["gt_sha256"] for item in test_items})
    return split


def load_pair(name: str, role: str) -> tuple[np.ndarray, np.ndarray]:
    if role not in {"train", "validation", "test"} or name not in split_names()[role]:
        raise ValueError("image is not in the requested split")
    folder = "Test" if role == "test" else "Train"
    low = np.asarray(Image.open(DATA / folder / "Input" / name).convert("L"), dtype=np.uint8)
    high = np.asarray(Image.open(DATA / folder / "GT" / name).convert("L"), dtype=np.uint8)
    if low.shape != high.shape or low.ndim != 2:
        raise ValueError(f"unmatched pair {name}")
    return low.copy(), high.copy()


def split_digest() -> str:
    text = json.dumps(split_names(), sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(text).hexdigest()
