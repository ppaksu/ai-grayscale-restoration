"""Cross-image stress test on images never used for model training."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from skimage import data
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from restoration.classical import gamma_brighten, bm3d_denoise
from restoration.io import ROOT
from restoration.pipeline import fuse, adaptive_fuse, restore
from ai.pretrained import denoise_dncnn, enhance_zero_dce


def crops():
    sources={"camera":data.camera(), "coins":data.coins(),
             "astronaut":cv2.cvtColor(data.astronaut(),cv2.COLOR_RGB2GRAY),
             "coffee":cv2.cvtColor(data.coffee(),cv2.COLOR_RGB2GRAY)}
    for name,image in sources.items():
        h,w=image.shape
        y,x=(h-192)//2,(w-192)//2
        yield name,image[y:y+192,x:x+192].copy()


def measure(ref,output):
    if isinstance(output,tuple):output=output[0]
    return float(peak_signal_noise_ratio(ref,output,data_range=255)),float(structural_similarity(ref,output,data_range=255))


def main():
    rows=[]
    # Warm all models before evaluating. These images are excluded from model
    # training and checkpoint selection; the results inform the UI mode policy.
    warm=np.full((32,32),127,np.uint8)
    for method in (denoise_dncnn,enhance_zero_dce):method(warm)
    for kind in ("lowlight","noise"):
        fuse(warm,kind);adaptive_fuse(warm,kind)
    for name,ref in crops():
        for exponent in (1.4,2.0,2.8):
            dark=np.uint8(np.clip(np.rint((ref/255)**exponent*.75*255),0,255))
            methods={"input":lambda x:x,"gamma":lambda x:gamma_brighten(x,.5),
                     "Zero-DCE":enhance_zero_dce,"fusion":lambda x:fuse(x,"lowlight"),
                     "adaptive":lambda x:adaptive_fuse(x,"lowlight")}
            for method,fn in methods.items():
                psnr,ssim=measure(ref,fn(dark))
                rows.append({"task":"lowlight","image":name,"severity":exponent,"method":method,
                             "psnr_db":round(psnr,4),"ssim":round(ssim,6)})
        for sigma in (10,25,40):
            rng=np.random.default_rng(20261211+sigma)
            noisy=np.uint8(np.clip(np.rint(ref.astype(float)+rng.normal(0,sigma,ref.shape)),0,255))
            methods={"input":lambda x:x,"BM3D":lambda x:bm3d_denoise(x,sigma),
                     "DnCNN":denoise_dncnn,"fusion":lambda x:fuse(x,"noise"),
                     "adaptive":lambda x:adaptive_fuse(x,"noise")}
            for method,fn in methods.items():
                psnr,ssim=measure(ref,fn(noisy))
                rows.append({"task":"noise","image":name,"severity":sigma,"method":method,
                             "psnr_db":round(psnr,4),"ssim":round(ssim,6)})
        dark=np.uint8(np.clip(np.rint((ref/255)**2*.75*255),0,255))
        rng=np.random.default_rng(20261211)
        mixed=np.uint8(np.clip(np.rint(dark.astype(float)+rng.normal(0,25,dark.shape)),0,255))
        for mode in ("fast","quality","recommended","adaptive","ultra"):
            psnr,ssim=measure(ref,restore(mixed,mode=mode,lowlight=True,noise=True).image)
            rows.append({"task":"combined","image":name,"severity":25,"method":mode,
                         "psnr_db":round(psnr,4),"ssim":round(ssim,6)})
    out=ROOT/"results/stress.csv"
    with out.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n");writer.writeheader();writer.writerows(rows)
    summary={}
    for task in ("lowlight","noise","combined"):
        summary[task]={}
        for method in sorted({r["method"] for r in rows if r["task"]==task}):
            matched=[r for r in rows if r["task"]==task and r["method"]==method]
            summary[task][method]={metric:round(float(np.mean([r[metric] for r in matched])),4)
                                   for metric in ("psnr_db","ssim")}
        if task!="combined":
            baseline="gamma" if task=="lowlight" else "DnCNN"
            summary[task]["adaptive_wins_vs_baseline"]=sum(
                next(r["psnr_db"] for r in rows if r["task"]==task and r["image"]==image and r["severity"]==severity and r["method"]=="adaptive")
                >next(r["psnr_db"] for r in rows if r["task"]==task and r["image"]==image and r["severity"]==severity and r["method"]==baseline)
                for image in ("camera","coins","astronaut","coffee")
                for severity in ((1.4,2.0,2.8) if task=="lowlight" else (10,25,40)))
    (ROOT/"results/stress_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))

if __name__=="__main__":main()
