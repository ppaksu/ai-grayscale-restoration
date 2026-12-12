"""Fixed, scene-disjoint pilot evaluation for the research models.

This reports a deliberately small synthetic test set, not official BSD68,
LOL or RealSR scores. Model loading is excluded from inference latency.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from ai.pretrained import (denoise_dncnn, denoise_drunet, denoise_restormer,
                           restore_preservation, upscale_edsr, upscale_swinir)
from ai.research_data import SPLITS, degrade, patches, source_hash
from restoration.classical import bm3d_denoise, gamma_brighten
from restoration.io import ROOT
from restoration.pipeline import fuse
from restoration.ultra import ultra_denoise, estimate_noise_sigma

RESULTS = ROOT / "results"


def bicubic_down_x4(clean: np.ndarray) -> np.ndarray:
    h, w = clean.shape
    if h % 4 or w % 4:
        raise ValueError("SR reference size must be divisible by four")
    return np.asarray(Image.fromarray(clean).resize((w // 4, h // 4), Image.Resampling.BICUBIC))


def bicubic_up_x4(low: np.ndarray) -> np.ndarray:
    h, w = low.shape
    return np.asarray(Image.fromarray(low).resize((w * 4, h * 4), Image.Resampling.BICUBIC))


def sync():
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def score(rows: list[dict], scenario: str, scene: str, index: int,
          clean: np.ndarray, source: np.ndarray, method: str, fn,
          sigma: int | None = None) -> np.ndarray:
    sync()
    start = perf_counter()
    output = fn(source)
    if isinstance(output, tuple):
        output = output[0]
    sync()
    elapsed = perf_counter() - start
    if output.shape != clean.shape or output.dtype != np.uint8:
        raise ValueError(f"{method}: unexpected output {output.shape}, {output.dtype}")
    psnr = None if np.array_equal(clean, output) else float(peak_signal_noise_ratio(clean, output, data_range=255))
    ssim = float(structural_similarity(clean, output, data_range=255))
    rows.append({"scenario": scenario, "scene": scene, "patch": index,
                 "sigma": "" if sigma is None else sigma, "method": method,
                 "source_sha256": hashlib.sha256(source.tobytes()).hexdigest(),
                 "psnr_db": None if psnr is None else round(psnr, 4), "ssim": round(ssim, 6),
                 "mae": round(float(np.abs(output.astype(np.float32)-clean).mean()), 4),
                 "brightness_error": round(float(output.mean()-clean.mean()), 4),
                 "false_highlights": round(float(np.mean((output >= 250) & (clean < 245))), 6),
                 "seconds": round(elapsed, 4)})
    return output


def warmup():
    sample = np.full((32, 32), 100, dtype=np.uint8)
    for fn in (denoise_dncnn, lambda x: denoise_drunet(x, 25),
               denoise_restormer, lambda x: restore_preservation(x)[0],
               lambda x: restore_preservation(x, strategy="repair")[0],
               upscale_edsr, upscale_swinir):
        fn(sample)
    sync()


def evaluate(count: int = 10, quick: bool = False) -> dict:
    if count < len(SPLITS["test"]):
        raise ValueError("count must include every test scene")
    RESULTS.mkdir(exist_ok=True)
    warmup()
    rows: list[dict] = []
    example = None
    seq_example = None
    test_patches = patches("test", count, 192, 20261211)
    for index, (name, clean) in enumerate(test_patches):
        rng = np.random.default_rng(20261211 + index)
        levels = (25,) if quick else (15, 25, 50)
        for sigma in levels:
            noisy = degrade(clean, "noise", rng, sigma=sigma)
            for method, fn in (
                ("DnCNN", denoise_dncnn),
                ("BM3D oracle", lambda z, s=sigma: bm3d_denoise(z, s)),
                ("Ultra estimated", ultra_denoise),
                ("DRUNet oracle", lambda z, s=sigma: denoise_drunet(z, s)),
                ("DRUNet estimated", denoise_drunet),
                ("Restormer blind", denoise_restormer),
            ):
                score(rows, "noise", name, index, clean, noisy, method, fn, sigma)
        dark = degrade(clean, "lowlight", rng)
        mixed = degrade(clean, "mixed", rng, sigma=25)
        for scenario, src in (("lowlight", dark), ("mixed", mixed)):
            methods = [
                ("gamma", lambda z: gamma_brighten(z, .5)),
                ("sequential fusion", lambda z: fuse(z, "lowlight")[0] if scenario == "lowlight"
                 else fuse(fuse(z, "lowlight")[0], "noise")[0]),
                ("preservation balanced", lambda z: restore_preservation(z)[0]),
                ("joint repair", lambda z: restore_preservation(z, strategy="repair")[0]),
            ]
            for method, fn in methods:
                out = score(rows, scenario, name, index, clean, src, method, fn)
                if index == 0 and scenario == "mixed" and method == "sequential fusion":
                    seq_example = out
                if index == 0 and scenario == "mixed" and method == "joint repair":
                    example = (clean, src, seq_example, out)
        # Identity track measures unwanted changes, especially on the dark Moon.
        for method, fn in (("preservation balanced", lambda z: restore_preservation(z)[0]),
                           ("joint repair", lambda z: restore_preservation(z, strategy="repair")[0]),
                           ("joint repair strength=0", lambda z: restore_preservation(z, strength=0, strategy="repair")[0])):
            score(rows, "identity_dark" if name == "moon" else "identity", name, index,
                  clean, clean, method, fn)
        if index < len(SPLITS["test"]) or not quick:
            # Pillow's bicubic downsampling includes antialias filtering.
            # OpenCV INTER_CUBIC downsampling aliasing made pretrained SR
            # models appear much worse than bicubic on this grayscale set.
            low = bicubic_down_x4(clean)
            for method, fn in (("bicubic", bicubic_up_x4),
                               ("EDSR", upscale_edsr), ("SwinIR-S", upscale_swinir)):
                score(rows, "sr_bicubic_x4", name, index, clean, low, method, fn)

    path = RESULTS / "research_eval.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["scenario"], row["method"], str(row["sigma"]))].append(row)
    summary = {}
    for (scenario, method, sigma), subset in grouped.items():
        key = method if not sigma else f"{method} σ={sigma}"
        means = {}
        for field in ("psnr_db", "ssim", "mae", "brightness_error", "false_highlights", "seconds"):
            values = [r[field] for r in subset if r[field] is not None]
            means[field] = round(float(np.mean(values)), 4) if values else None
        summary.setdefault(scenario, {})[key] = means | {
            "count": len(subset), "latency_p95": round(float(np.percentile([r["seconds"] for r in subset], 95)), 4)}
    manifest = {"description": "scene-disjoint synthetic pilot; not an official dataset score",
                "seed": 20261211, "test_patches": count, "crop_side": 192,
                "scene_splits": {split: list(names) for split, names in SPLITS.items()},
                "source_sha256": {name: source_hash(name) for names in SPLITS.values() for name in names},
                "noise_levels": list(levels), "sr_resize": "Pillow BICUBIC down/up x4 with antialiasing on downsample",
                "timing": "model loading excluded; torch.mps.synchronize after inference",
                "results": summary}
    (RESULTS / "research_eval_summary.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    if example is not None:
        from PIL import ImageDraw
        clean, src, sequential, out = example
        canvas = Image.new("L", (192*4, 192+28), 255)
        draw = ImageDraw.Draw(canvas)
        for i, (label, array) in enumerate((("clean", clean), ("mixed", src),
                                            ("sequential", sequential), ("joint", out))):
            canvas.paste(Image.fromarray(array), (i*192, 28))
            draw.text((i*192+8, 8), label, fill=0)
        canvas.save(RESULTS / "research_joint_example.png")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.count, args.quick)["results"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
