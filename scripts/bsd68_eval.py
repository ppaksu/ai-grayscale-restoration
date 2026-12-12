"""External BSD68 subset denoising comparison with pinned source images."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict

import numpy as np
from PIL import Image

from ai.pretrained import denoise_dncnn, denoise_drunet, denoise_restormer
from ai.research_data import degrade
from restoration.classical import bm3d_denoise
from restoration.io import ROOT
from restoration.pipeline import adaptive_fuse
from restoration.ultra import ultra_denoise
from scripts.download_bsd68 import DEST
from scripts.research_eval import score, warmup


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--levels", type=int, nargs="+", default=[15, 25, 50])
    args = parser.parse_args()
    manifest_path = DEST / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("run python scripts/download_bsd68.py --count 20 first")
    manifest = json.loads(manifest_path.read_text())
    files = manifest["images"][:args.count]
    if len(files) != args.count:
        raise ValueError("requested more images than the pinned local manifest contains")
    warmup()
    rows = []
    for index, item in enumerate(files):
        full = np.asarray(Image.open(DEST / item["name"]).convert("L"), dtype=np.uint8)
        h, w = full.shape
        if h < 192 or w < 192:
            raise ValueError(f"{item['name']} is smaller than the fixed crop")
        clean = full[(h-192)//2:(h+192)//2, (w-192)//2:(w+192)//2].copy()
        for sigma in args.levels:
            rng = np.random.default_rng(20261211 + index * 100 + sigma)
            noisy = degrade(clean, "noise", rng, sigma=sigma)
            for name, fn in (("DnCNN", denoise_dncnn),
                             ("current recommended", lambda z: adaptive_fuse(z, "noise")[0]),
                             ("BM3D oracle", lambda z, s=sigma: bm3d_denoise(z, s)),
                             ("Ultra estimated", ultra_denoise),
                             ("DRUNet oracle", lambda z, s=sigma: denoise_drunet(z, s)),
                             ("DRUNet estimated", denoise_drunet),
                             ("Restormer blind", denoise_restormer)):
                score(rows, "BSD68_center192", item["name"], index, clean, noisy, name, fn, sigma)
        print(f"evaluated {item['name']}", flush=True)
    out = ROOT / "results/bsd68_eval.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["sigma"], row["method"])].append(row)
    summary = {f"{sigma}/{method}": {"psnr_db": round(float(np.mean([r["psnr_db"] for r in group])), 4),
                                      "ssim": round(float(np.mean([r["ssim"] for r in group])), 5),
                                      "seconds": round(float(np.mean([r["seconds"] for r in group])), 4),
                                      "count": len(group)}
               for (sigma, method), group in grouped.items()}
    payload = {"description": "BSD68 fixed first-N images, center 192x192 crop; not full official BSD68 score",
               "source_manifest": str(manifest_path.relative_to(ROOT)), "seed": 20261211,
               "count": args.count, "levels": args.levels, "results": summary}
    (ROOT / "results/bsd68_eval_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
