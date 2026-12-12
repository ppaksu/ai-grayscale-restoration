"""Scene-disjoint bundled images and deterministic synthetic degradations.

These are a small, reproducible pilot set, not a published benchmark score.
No crop from a test scene appears in training or validation.
"""
from __future__ import annotations

import hashlib
import cv2
import numpy as np
from skimage import data

from restoration.io import load_sample

SPLITS = {
    "train": ("Pentagon", "Snow", "camera", "coins", "brick", "grass", "clock", "chelsea", "astronaut", "coffee"),
    "validation": ("Lena", "page", "text"),
    "test": ("Public Square", "moon", "gravel", "rocket", "horse"),
}


def scene(name: str) -> np.ndarray:
    if name in {"Pentagon", "Snow", "Lena", "Public Square"}:
        return load_sample(name)
    image = getattr(data, name)()
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if image.dtype == np.bool_:
        image = image.astype(np.uint8) * 255
    return np.ascontiguousarray(image, dtype=np.uint8)


def source_hash(name: str) -> str:
    return hashlib.sha256(scene(name).tobytes()).hexdigest()


def patches(split: str, count: int, side: int, seed: int) -> list[tuple[str, np.ndarray]]:
    if split not in SPLITS:
        raise ValueError(split)
    rng = np.random.default_rng(seed)
    names = SPLITS[split]
    images = {name: scene(name) for name in names}
    out = []
    for index in range(count):
        name = names[index % len(names)]
        image = images[name]
        h, w = image.shape
        y = int(rng.integers(h - side + 1))
        x = int(rng.integers(w - side + 1))
        patch = image[y:y+side, x:x+side].copy()
        if split == "train":
            if rng.random() < 0.5:
                patch = np.fliplr(patch).copy()
            if rng.random() < 0.5:
                patch = np.flipud(patch).copy()
        out.append((name, patch))
    return out


def degrade(clean: np.ndarray, kind: str, rng: np.random.Generator,
            sigma: float | None = None) -> np.ndarray:
    if kind not in {"identity", "lowlight", "noise", "mixed"}:
        raise ValueError(kind)
    x = clean.astype(np.float32) / 255.0
    if kind in {"lowlight", "mixed"}:
        gamma = float(rng.uniform(1.7, 2.7))
        gain = float(rng.uniform(.60, .85))
        x = x ** gamma * gain
    if kind in {"noise", "mixed"}:
        level = float(sigma if sigma is not None else rng.choice([15, 25, 40]))
        # Shot noise is included only in the mixed track. The Gaussian noise
        # track stays comparable to published sigma-15/25/50 settings.
        if kind == "mixed":
            x = rng.poisson(np.maximum(x, 0) * 200).astype(np.float32) / 200
        x = x + rng.normal(0, level / 255, x.shape).astype(np.float32)
    return np.clip(np.rint(x * 255), 0, 255).astype(np.uint8)
