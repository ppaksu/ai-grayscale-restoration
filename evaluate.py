"""Reproducible held-out evaluation. No patch from Public Square is used in training."""
from __future__ import annotations
import csv
import json
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import pyiqa
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from ai.pretrained import denoise_dncnn, enhance_zero_dce, upscale_edsr, upscale_real_esrgan
from restoration.classical import bilateral, bm3d_denoise, clahe, gamma_brighten, resize_x4
from restoration.io import ROOT, load_sample
from restoration.pipeline import fuse, adaptive_fuse
from restoration.ultra import ultra_denoise

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
NIQE = pyiqa.create_metric("niqe", device="cpu")


def c_baseline(method: str, image: np.ndarray) -> np.ndarray:
    exe = ROOT / "c_baseline/baselines"
    if not exe.exists():
        subprocess.run(["make", "-C", str(exe.parent)], check=True, capture_output=True)
    with tempfile.TemporaryDirectory() as temp:
        src, dst = Path(temp)/"in.raw", Path(temp)/"out.raw"
        image.tofile(src)
        subprocess.run([str(exe), method, str(src), str(image.shape[1]), str(image.shape[0]), str(dst)],
                       check=True, capture_output=True)
        return np.fromfile(dst, np.uint8).reshape(image.shape)


def metrics(gt: np.ndarray, output: np.ndarray) -> tuple[float,float]:
    return float(peak_signal_noise_ratio(gt, output, data_range=255)), float(structural_similarity(gt, output, data_range=255))


def run_method(rows: list[dict], scenario: str, case: int, name: str, gt: np.ndarray, src: np.ndarray, fn) -> np.ndarray:
    start = perf_counter(); output=fn(src); elapsed=perf_counter()-start
    if isinstance(output, tuple): output=output[0]
    psnr, ssim = metrics(gt, output)
    niqe_input=torch.from_numpy(output.copy()).float()[None,None].repeat(1,3,1,1)/255
    with torch.inference_mode(): niqe=float(NIQE(niqe_input).item())
    rows.append({"scenario":scenario,"case":case,"method":name,"psnr_db":round(psnr,4),
                 "ssim":round(ssim,6),"niqe":round(niqe,4),"seconds":round(elapsed,4)})
    return output


def main():
    source = load_sample("Public Square")
    coords=[(80,80),(300,440),(650,740)]
    rows=[]
    rng=np.random.default_rng(20261211)
    # Model initialization is outside the measured processing time.
    denoise_dncnn(source[:32,:32]); enhance_zero_dce(source[:32,:32])
    fuse(source[:32,:32],"noise"); fuse(source[:32,:32],"lowlight")
    adaptive_fuse(source[:32,:32],"noise");adaptive_fuse(source[:32,:32],"lowlight")
    for i,(y,x) in enumerate(coords):
        gt=source[y:y+192,x:x+192].copy()
        dark=np.clip(np.rint((gt/255.0)**2 * .75*255),0,255).astype(np.uint8)
        noisy=np.clip(np.rint(gt.astype(np.float32)+rng.normal(0,25,gt.shape)),0,255).astype(np.uint8)
        run_method(rows,"lowlight",i,"input",gt,dark,lambda z:z)
        for name,fn in [("C histogram",lambda z:c_baseline("hist",z)),
                        ("gamma",lambda z:gamma_brighten(z,.5)),("CLAHE",clahe),
                        ("Zero-DCE",enhance_zero_dce),("fusion",lambda z:fuse(z,"lowlight")),
                        ("adaptive",lambda z:adaptive_fuse(z,"lowlight"))]:
            run_method(rows,"lowlight",i,name,gt,dark,fn)
        run_method(rows,"noise",i,"input",gt,noisy,lambda z:z)
        for name,fn in [("C mean 21",lambda z:c_baseline("mean",z)),("bilateral",bilateral),
                        ("BM3D",bm3d_denoise),("DnCNN",denoise_dncnn),
                        ("fusion",lambda z:fuse(z,"noise")),
                        ("adaptive",lambda z:adaptive_fuse(z,"noise")),
                        ("Ultra 50/50",ultra_denoise)]:
            run_method(rows,"noise",i,name,gt,noisy,fn)
    # Upscaling is evaluated on a held-out 192×192 region downsampled to 48×48.
    gt=source[430:622,550:742].copy()
    low=cv2.resize(gt,(48,48),interpolation=cv2.INTER_AREA)
    upscale_edsr(low[:16,:16]); upscale_real_esrgan(low[:16,:16])
    for name,fn in [("C bilinear",lambda z:c_upscale(z)),
                    ("bicubic",lambda z:resize_x4(z,"bicubic")),
                    ("EDSR",upscale_edsr),("Real-ESRGAN",upscale_real_esrgan)]:
        run_method(rows,"upscale",0,name,gt,low,fn)
    with (RESULTS/"benchmark.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n");writer.writeheader();writer.writerows(rows)
    summary={}
    for scenario in ("lowlight","noise","upscale"):
        summary[scenario]={}
        for name in sorted({r["method"] for r in rows if r["scenario"]==scenario}):
            subset=[r for r in rows if r["scenario"]==scenario and r["method"]==name]
            summary[scenario][name]={field:round(float(np.mean([r[field] for r in subset])),4)
                                     for field in ("psnr_db","ssim","niqe","seconds")}
    (RESULTS/"benchmark_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))


def c_upscale(image):
    exe=ROOT/"c_baseline/baselines"
    with tempfile.TemporaryDirectory() as temp:
        src,dst=Path(temp)/"in.raw",Path(temp)/"out.raw"
        image.tofile(src)
        subprocess.run([str(exe),"bilinear",str(src),str(image.shape[1]),str(image.shape[0]),str(dst)],
                       check=True,capture_output=True)
        return np.fromfile(dst,np.uint8).reshape(image.shape[0]*4,image.shape[1]*4)

if __name__=="__main__": main()
