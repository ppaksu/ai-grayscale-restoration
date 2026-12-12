"""Measure how low-light restorers change already acceptable grayscale scenes."""
from __future__ import annotations

import csv

import numpy as np
from PIL import Image
from skimage import data

from ai.pretrained import enhance_retinexformer, restore_preservation
from restoration.io import ROOT, load_sample


def main():
    scenes = {"Public Square": load_sample("Public Square")}
    for name in ("moon", "gravel", "rocket", "horse"):
        raw = getattr(data, name)()
        if raw.dtype == np.bool_:
            raw = raw.astype(np.uint8) * 255
        scenes[name] = np.asarray(Image.fromarray(raw).convert("L"), dtype=np.uint8)
    methods = {
        "synthetic joint": lambda x: restore_preservation(x, strategy="repair")[0],
        "real fine-tuned": lambda x: restore_preservation(x, strategy="real")[0],
        "Retinexformer gray-adapted": enhance_retinexformer,
    }
    rows = []
    for name, full in scenes.items():
        original = full[:192, :192].copy()
        for method, fn in methods.items():
            output = fn(original)
            rows.append({"scene": name, "method": method,
                         "mae_from_original": round(float(np.abs(output.astype(np.float32) - original).mean()), 4),
                         "mean_brightness_change": round(float(output.mean() - original.mean()), 4)})
    path = ROOT / "results/real_identity_eval.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(path)


if __name__ == "__main__":
    main()
