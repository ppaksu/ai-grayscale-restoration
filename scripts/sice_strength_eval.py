"""Show the enhancement versus preservation tradeoff for manual strength."""
from __future__ import annotations

import csv
import json

import numpy as np
from PIL import Image, ImageOps
from skimage.metrics import peak_signal_noise_ratio

from ai.pretrained import enhance_retinexformer
from restoration.io import ROOT
from scripts.sice_eval import DATA, SIDE, load_gray


def blend(source: np.ndarray, enhanced: np.ndarray, strength: float) -> np.ndarray:
    return np.clip(np.rint(source.astype(np.float32) + strength *
                          (enhanced.astype(np.float32) - source)), 0, 255).astype(np.uint8)


def main():
    manifest = json.loads((DATA / "manifest.json").read_text())
    rows = []
    for index, item in enumerate(manifest["scenes"]):
        folder = DATA / "test/samples" / item["scene"]
        with Image.open(folder / "label.jpg") as image:
            w, h = ImageOps.exif_transpose(image).size
        ratio = SIDE / max(w, h)
        size = max(1, round(w * ratio)), max(1, round(h * ratio))
        high = load_gray(folder / "label.jpg", size)
        low = load_gray(folder / "low1.jpg", size)
        for task, source in (("enhance_low1", low), ("preserve_label", high)):
            full = enhance_retinexformer(source)
            for strength in (0.0, 0.25, 0.5, 0.75, 1.0):
                result = blend(source, full, strength)
                rows.append({"scene": item["scene"], "task": task, "strength": strength,
                             "psnr_db": (round(float(peak_signal_noise_ratio(high, result, data_range=255)), 4)
                                         if task == "enhance_low1" else ""),
                             "mae": round(float(np.abs(high.astype(np.float32) - result).mean()), 4),
                             "brightness_error": round(float(result.mean() - high.mean()), 4)})
        if index % 10 == 9:
            print(f"evaluated {index + 1}/47", flush=True)
    with (ROOT / "results/sice_strength_eval.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
