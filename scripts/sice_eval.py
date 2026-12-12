"""Cross-dataset grayscale audit on all 47 pinned SICE test scenes.

The same label is used once as a reference for low1 enhancement, and once as
an already acceptable input for a preservation stress test. Images are resized
to a 512-pixel long side for a common compute budget; these are not official
SICE RGB benchmark scores.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageOps
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from ai.pretrained import enhance_retinexformer, restore_preservation
from restoration.io import ROOT
from restoration.pipeline import fuse, restore

DATA = ROOT / "data/generated/SICE"
SIDE = 512


def sync():
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def load_gray(path: Path, size: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as file:
        image = ImageOps.exif_transpose(file).convert("L")
        return np.asarray(image.resize(size, Image.Resampling.BICUBIC), dtype=np.uint8)


def main():
    manifest = json.loads((DATA / "manifest.json").read_text())
    if manifest["count"] != 47 or manifest["exposure"] != "low1.jpg":
        raise ValueError("unexpected SICE subset")
    methods = {
        "input": lambda x: x,
        "recommended auto": lambda x: restore(x, mode="recommended").image,
        "confidence auto": lambda x: restore(x, mode="confidence").image,
        "current fusion manual": lambda x: fuse(x, "lowlight")[0],
        "synthetic joint manual": lambda x: restore_preservation(x, strategy="repair")[0],
        "real fine-tuned manual": lambda x: restore_preservation(x, strategy="real")[0],
        "Retinexformer manual": enhance_retinexformer,
    }
    rows = []
    for index, item in enumerate(manifest["scenes"]):
        folder = DATA / "test/samples" / item["scene"]
        with Image.open(folder / "label.jpg") as label_file:
            w, h = ImageOps.exif_transpose(label_file).size
        ratio = SIDE / max(w, h)
        size = max(1, round(w * ratio)), max(1, round(h * ratio))
        high = load_gray(folder / "label.jpg", size)
        low = load_gray(folder / "low1.jpg", size)
        for task, source in (("enhance_low1", low), ("preserve_label", high)):
            for method, fn in methods.items():
                sync()
                start = perf_counter()
                output = fn(source)
                sync()
                elapsed = perf_counter() - start
                if output.shape != high.shape or output.dtype != np.uint8:
                    raise ValueError(f"invalid output for {item['scene']}/{method}")
                rows.append({"scene": item["scene"], "task": task, "method": method,
                             "psnr_db": (round(float(peak_signal_noise_ratio(high, output, data_range=255)), 4)
                                         if task == "enhance_low1" else ""),
                             "ssim": round(float(structural_similarity(high, output, data_range=255)), 6),
                             "mae": round(float(np.abs(high.astype(np.float32) - output).mean()), 4),
                             "brightness_error": round(float(output.mean() - high.mean()), 4),
                             "seconds": round(elapsed, 4)})
        if index % 10 == 9:
            print(f"evaluated {index + 1}/47", flush=True)
    results = ROOT / "results"
    with (results / "sice_eval.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for task in ("enhance_low1", "preserve_label"):
        summary[task] = {}
        for method in methods:
            subset = [r for r in rows if r["task"] == task and r["method"] == method]
            summary[task][method] = {
                key: round(float(np.mean([r[key] for r in subset])), 4)
                for key in ("psnr_db", "ssim", "mae", "brightness_error", "seconds")
                if key != "psnr_db" or task == "enhance_low1"
            }
    payload = {"description": "SICE 47 test scenes, pinned low1 and label; PIL grayscale and 512-pixel long side; nonofficial scores",
               "source_mirror": manifest["source_mirror"], "revision": manifest["revision"],
               "scene_count": len(manifest["scenes"]),
               "confidence_threshold_selected_from": "LOL-v2 Real Train-held-out validation labels",
               "routing_revised_after_initial_sice_inspection": True,
               "results": summary}
    (results / "sice_eval_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
