"""Evaluate grayscale restoration on the original LOL-v2 Real Test pairs."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from ai.pretrained import enhance_retinexformer, restore_preservation
from ai.real_data import DATA, load_pair, split_digest, split_names
from restoration.classical import gamma_brighten
from restoration.io import ROOT
from restoration.pipeline import fuse, restore


def sync():
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def main():
    names = split_names()["test"]
    manifest = json.loads((DATA / "manifest.json").read_text())
    gt_hash = {item["name"]: item["gt_sha256"] for item in manifest["splits"]["Test"]}
    if len(names) != 100:
        raise ValueError("expected the complete original 100-pair Test split")
    methods = {
        "input": lambda x: x,
        "gamma": lambda x: gamma_brighten(x, .5),
        "current fusion": lambda x: fuse(x, "lowlight")[0],
        "confidence auto": lambda x: restore(x, mode="confidence").image,
        "synthetic joint": lambda x: restore_preservation(x, strategy="repair")[0],
        "real fine-tuned": lambda x: restore_preservation(x, strategy="real")[0],
        "Retinexformer gray-adapted": enhance_retinexformer,
    }
    warm = np.full((32, 32), 100, np.uint8)
    for method in list(methods.values())[1:]:
        method(warm)
    sync()
    rows = []
    showcase = None
    for index, name in enumerate(names):
        low, high = load_pair(name, "test")
        outputs = {}
        for label, method in methods.items():
            sync()
            start = perf_counter()
            output = method(low)
            sync()
            elapsed = perf_counter() - start
            if output.shape != high.shape or output.dtype != np.uint8:
                raise ValueError(f"{name}/{label}: unexpected output")
            outputs[label] = output
            rows.append({"image": name, "scene_group": gt_hash[name], "method": label,
                         "psnr_db": round(float(peak_signal_noise_ratio(high, output, data_range=255)), 4),
                         "ssim": round(float(structural_similarity(high, output, data_range=255)), 6),
                         "mae": round(float(np.abs(high.astype(np.float32)-output).mean()), 4),
                         "brightness_error": round(float(output.mean()-high.mean()), 4),
                         "seconds": round(elapsed, 4)})
        if index == 0:
            showcase = (high, low, outputs["current fusion"], outputs["synthetic joint"],
                        outputs["real fine-tuned"], outputs["Retinexformer gray-adapted"])
        if index % 10 == 9:
            print(f"evaluated {index + 1}/100", flush=True)
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    path = results / "lolv2_real_eval.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for method in methods:
        subset = [row for row in rows if row["method"] == method]
        summary[method] = {field: round(float(np.mean([row[field] for row in subset])), 4)
                           for field in ("psnr_db", "ssim", "mae", "brightness_error", "seconds")}
        groups: dict[str, list[dict]] = {}
        for row in subset:
            groups.setdefault(row["scene_group"], []).append(row)
        summary[method]["scene_mean_psnr_db"] = round(float(np.mean([
            np.mean([row["psnr_db"] for row in group]) for group in groups.values()])), 4)
    payload = {"description": "LOL-v2 Real complete 100-pair test split converted to PIL grayscale; not official RGB scores",
               "mirror": "https://huggingface.co/datasets/okhater/lolv2-real",
               "source_manifest": str((DATA / "manifest.json").relative_to(ROOT)),
               "split_sha256": split_digest(), "test_count": len(names),
               "independent_gt_groups": len(set(gt_hash.values())),
               "checkpoint_selection_used_test": False,
               "method_comparison_has_been_inspected_before": True,
               "results": summary}
    (results / "lolv2_real_eval_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    if showcase is not None:
        h, w = showcase[0].shape
        canvas = Image.new("L", (w * 3, (h + 30) * 2), 255)
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default(size=18)
        for i, (title, array) in enumerate(zip(("Ground truth", "Low-light input", "Current fusion",
                                                "Synthetic joint", "Real fine-tuned", "Retinexformer"), showcase)):
            x, y = (i % 3) * w, (i // 3) * (h + 30)
            canvas.paste(Image.fromarray(array), (x, y + 30))
            draw.text((x + 8, y + 5), title, fill=0, font=font)
        canvas.save(results / "lolv2_real_example.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
