"""Final cross-image check of the recommended routing policy."""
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

from restoration.io import ROOT
from restoration.pipeline import restore


def images():
    sources={"moon":data.moon(),"chelsea":cv2.cvtColor(data.chelsea(),cv2.COLOR_RGB2GRAY)}
    for name,im in sources.items():
        h,w=im.shape;y,x=(h-192)//2,(w-192)//2
        yield name,im[y:y+192,x:x+192].copy()


def main():
    rows=[]
    for name,gt in images():
        for exponent in (1.4,2.0,2.8):
            inp=np.uint8(np.clip(np.rint((gt/255)**exponent*.75*255),0,255))
            for mode in ("quality","recommended","adaptive"):
                output=restore(inp,mode=mode,lowlight=True,noise=False).image
                rows.append({"task":"lowlight","image":name,"severity":exponent,"mode":mode,
                             "psnr_db":round(float(peak_signal_noise_ratio(gt,output,data_range=255)),4),
                             "ssim":round(float(structural_similarity(gt,output,data_range=255)),6)})
        for sigma in (10,25,40):
            rng=np.random.default_rng(20261211+sigma)
            inp=np.uint8(np.clip(np.rint(gt.astype(float)+rng.normal(0,sigma,gt.shape)),0,255))
            for mode in ("quality","recommended","adaptive"):
                output=restore(inp,mode=mode,lowlight=False,noise=True).image
                rows.append({"task":"noise","image":name,"severity":sigma,"mode":mode,
                             "psnr_db":round(float(peak_signal_noise_ratio(gt,output,data_range=255)),4),
                             "ssim":round(float(structural_similarity(gt,output,data_range=255)),6)})
        dark=np.uint8(np.clip(np.rint((gt/255)**2*.75*255),0,255))
        rng=np.random.default_rng(20261211)
        both=np.uint8(np.clip(np.rint(dark.astype(float)+rng.normal(0,25,dark.shape)),0,255))
        for mode in ("fast","quality","recommended","adaptive","ultra"):
            output=restore(both,mode=mode,lowlight=True,noise=True).image
            rows.append({"task":"combined","image":name,"severity":25,"mode":mode,
                         "psnr_db":round(float(peak_signal_noise_ratio(gt,output,data_range=255)),4),
                         "ssim":round(float(structural_similarity(gt,output,data_range=255)),6)})
    with (ROOT/"results/holdout.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n");writer.writeheader();writer.writerows(rows)
    summary={}
    for task in ("lowlight","noise","combined"):
        summary[task]={}
        for mode in (("fast","quality","recommended","adaptive","ultra") if task=="combined" else ("quality","recommended","adaptive")):
            selection=[r for r in rows if r["task"]==task and r["mode"]==mode]
            summary[task][mode]={metric:round(float(np.mean([r[metric] for r in selection])),4)
                                 for metric in ("psnr_db","ssim")}
    (ROOT/"results/holdout_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))

if __name__=="__main__":main()
