"""Blind DnCNN/BM3D consensus evaluation across varied scenes."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import sys
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from skimage import data
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from ai.pretrained import denoise_dncnn
from restoration.classical import bm3d_denoise
from restoration.io import ROOT, load_sample
from restoration.ultra import estimate_noise_sigma, ultra_denoise


def scenes():
    sources={
        "camera":data.camera(), "coins":data.coins(),
        "astronaut":cv2.cvtColor(data.astronaut(),cv2.COLOR_RGB2GRAY),
        "coffee":cv2.cvtColor(data.coffee(),cv2.COLOR_RGB2GRAY),
        "moon":data.moon(), "chelsea":cv2.cvtColor(data.chelsea(),cv2.COLOR_RGB2GRAY),
        "brick":data.brick(), "grass":data.grass(),
        "public_square":load_sample("Public Square"),
    }
    for name,im in sources.items():
        h,w=im.shape;y,x=(h-192)//2,(w-192)//2
        yield name,im[y:y+192,x:x+192].copy()


def main():
    rows=[]
    for name,gt in scenes():
        for sigma in (10,25,40):
            rng=np.random.default_rng(20261211+sigma)
            inp=np.uint8(np.clip(np.rint(gt.astype(float)+rng.normal(0,sigma,gt.shape)),0,255))
            wavelet=estimate_noise_sigma(inp)
            deep_for_estimation=denoise_dncnn(inp).astype(np.float32)
            residual=np.median(np.abs(inp.astype(np.float32)-deep_for_estimation))/.67448975
            estimated=float(np.clip((wavelet+residual)/2,1,60))
            methods={"DnCNN":lambda:denoise_dncnn(inp),
                     "BM3D blind":lambda:bm3d_denoise(inp,estimated)}
            for method,fn in methods.items():
                start=perf_counter();result=fn();seconds=perf_counter()-start
                rows.append({"image":name,"sigma":sigma,"wavelet_sigma":round(wavelet,2),
                             "used_sigma":round(estimated,2) if method=="BM3D blind" else "",
                             "method":method,"psnr_db":round(float(peak_signal_noise_ratio(gt,result,data_range=255)),4),
                             "ssim":round(float(structural_similarity(gt,result,data_range=255)),6),
                             "seconds":round(seconds,4)})
            start=perf_counter();result,used=ultra_denoise(inp);seconds=perf_counter()-start
            rows.append({"image":name,"sigma":sigma,"wavelet_sigma":round(wavelet,2),
                         "used_sigma":round(used,2),"method":"Ultra 50/50",
                         "psnr_db":round(float(peak_signal_noise_ratio(gt,result,data_range=255)),4),
                         "ssim":round(float(structural_similarity(gt,result,data_range=255)),6),
                         "seconds":round(seconds,4)})
    with (ROOT/"results/ultra.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader();writer.writerows(rows)
    groups={"development":["camera","coins","astronaut","coffee","public_square"],
            "challenge":["moon","chelsea","brick","grass"]}
    summary={}
    for group,names in groups.items():
        summary[group]={}
        for method in ("DnCNN","BM3D blind","Ultra 50/50"):
            subset=[r for r in rows if r["image"] in names and r["method"]==method]
            summary[group][method]={field:round(float(np.mean([r[field] for r in subset])),4)
                                    for field in ("psnr_db","ssim","seconds")}
        cases={(r["image"],r["sigma"]) for r in rows if r["image"] in names}
        summary[group]["ultra_wins_vs_both"]=sum(
            next(r["psnr_db"] for r in rows if r["image"]==name and r["sigma"]==sigma and r["method"]=="Ultra 50/50")
            >max(r["psnr_db"] for r in rows if r["image"]==name and r["sigma"]==sigma and r["method"] in {"DnCNN","BM3D blind"})
            for name,sigma in cases)
        summary[group]["cases"]=len(cases)
    (ROOT/"results/ultra_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))

if __name__=="__main__":main()
