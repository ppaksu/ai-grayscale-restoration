"""Audit exposure-label shift between LOL-v2 Real Train and Test.

Repeated exposures of one ground-truth photo count as one scene.
This describes the dataset; it never adjusts a model using Test labels.
"""
from __future__ import annotations

import json

import numpy as np
from PIL import Image

from ai.real_data import DATA
from restoration.io import ROOT


def scene_means(manifest: dict, split: str) -> tuple[np.ndarray, np.ndarray]:
    representatives = {}
    for item in manifest["splits"][split]:
        representatives.setdefault(item["gt_sha256"], item["name"])
    labels, inputs = [], []
    for name in representatives.values():
        folder = DATA / split
        with Image.open(folder / "GT" / name) as image:
            labels.append(float(np.asarray(image.convert("L"), dtype=np.float32).mean()))
        with Image.open(folder / "Input" / name) as image:
            inputs.append(float(np.asarray(image.convert("L"), dtype=np.float32).mean()))
    return np.array(labels), np.array(inputs)


def main():
    manifest = json.loads((DATA / "manifest.json").read_text())
    train_gt, train_low = scene_means(manifest, "Train")
    test_gt, test_low = scene_means(manifest, "Test")
    rng = np.random.default_rng(20261212)
    boot = (rng.choice(test_gt, size=(5000, len(test_gt)), replace=True).mean(axis=1) -
            rng.choice(train_gt, size=(5000, len(train_gt)), replace=True).mean(axis=1))
    payload = {
        "description": "PIL grayscale mean brightness per unique GT-hash scene; descriptive audit only",
        "train_scenes": len(train_gt), "test_scenes": len(test_gt),
        "train_gt_mean": round(float(train_gt.mean()), 4),
        "test_gt_mean": round(float(test_gt.mean()), 4),
        "gt_difference": round(float(test_gt.mean() - train_gt.mean()), 4),
        "gt_relative_difference_percent": round(float(100 * (test_gt.mean() / train_gt.mean() - 1)), 2),
        "gt_difference_bootstrap_95": [round(float(x), 4) for x in np.percentile(boot, [2.5, 97.5])],
        "train_low_mean": round(float(train_low.mean()), 4),
        "test_low_mean": round(float(test_low.mean()), 4),
        "low_relative_difference_percent": round(float(100 * (test_low.mean() / train_low.mean() - 1)), 2),
    }
    (ROOT / "results/lolv2_shift_audit.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
