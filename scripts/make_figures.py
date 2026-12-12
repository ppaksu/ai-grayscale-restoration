"""Make report-ready figures from the held-out evaluation conditions."""
from __future__ import annotations
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import matplotlib.pyplot as plt
import numpy as np
from ai.pretrained import denoise_dncnn, upscale_edsr
from skimage import data
from restoration.classical import gamma_brighten, bm3d_denoise
from restoration.io import ROOT, load_sample
from restoration.pipeline import restore
from restoration.ultra import ultra_denoise
from evaluate import c_baseline

OUT=ROOT/"results/figures"
OUT.mkdir(parents=True,exist_ok=True)


def strip(name, images, labels):
    fig,axes=plt.subplots(1,len(images),figsize=(3.1*len(images),3.6))
    for ax,image,label in zip(axes,images,labels):
        ax.imshow(image,cmap="gray",vmin=0,vmax=255,interpolation="nearest")
        ax.set_title(label,fontsize=12);ax.axis("off")
    fig.tight_layout();fig.savefig(OUT/name,dpi=180,bbox_inches="tight");plt.close(fig)


def main():
    src=load_sample("Public Square")[300:492,440:632]
    dark=np.uint8(np.clip(np.rint((src/255)**2*.75*255),0,255))
    rng=np.random.default_rng(20261211)
    noisy=np.uint8(np.clip(np.rint(src.astype(float)+rng.normal(0,25,src.shape)),0,255))
    strip("lowlight.png",[src,dark,c_baseline("hist",dark),gamma_brighten(dark,.5)],
          ["Ground truth","Dark input","C histogram","Gamma / fusion"])
    strip("noise.png",[src,noisy,c_baseline("mean",noisy),denoise_dncnn(noisy)],
          ["Ground truth","Noisy input","C mean 21","DnCNN / fusion"])
    gt=src; low=cv2.resize(src,(48,48),interpolation=cv2.INTER_AREA)
    strip("upscale.png",[gt,cv2.resize(low,(192,192),interpolation=cv2.INTER_NEAREST),
                          c_upscale(low),upscale_edsr(low)],
          ["Ground truth","Low resolution","C bilinear ×4","EDSR ×4"])
    camera=data.camera()[128:384,128:384]
    rng=np.random.default_rng(20261211)
    noisy_camera=np.uint8(np.clip(np.rint(camera.astype(float)+rng.normal(0,25,camera.shape)),0,255))
    improved=restore(noisy_camera,mode="recommended",lowlight=False,noise=True).image
    strip("showcase_noise.png",[camera,noisy_camera,c_baseline("mean",noisy_camera),improved],
          ["Ground truth","Noisy input","C mean 21","Recommended AI"])
    ultra,sigma=ultra_denoise(noisy_camera)
    strip("showcase_ultra.png",[camera,noisy_camera,denoise_dncnn(noisy_camera),
                                bm3d_denoise(noisy_camera,sigma),ultra],
          ["Ground truth","Noisy input","DnCNN","BM3D","Ultra blend"])
    dark_camera=np.uint8(np.clip(np.rint((camera/255)**2.8*.75*255),0,255))
    experimental=restore(dark_camera,mode="adaptive",lowlight=True,noise=False).image
    strip("showcase_lowlight.png",[camera,dark_camera,gamma_brighten(dark_camera,.5),experimental],
          ["Ground truth","Severely dark input","Fixed gamma","Experimental AI"])
    summary=json.loads((ROOT/"results/benchmark_summary.json").read_text())
    choices={"lowlight":["input","C histogram","CLAHE","Zero-DCE","gamma","fusion","adaptive"],
             "noise":["input","C mean 21","bilateral","BM3D","DnCNN","fusion","adaptive","Ultra 50/50"],
             "upscale":["C bilinear","bicubic","EDSR","Real-ESRGAN"]}
    fig,axes=plt.subplots(1,3,figsize=(16,4.5))
    for ax,(scenario,names) in zip(axes,choices.items()):
        values=[summary[scenario][n]["psnr_db"] for n in names]
        colors=["#6687ae" if not (n.startswith("C ") or n=="input") else "#777777" for n in names]
        ax.barh(names,values,color=colors)
        ax.invert_yaxis();ax.set_title(scenario.title());ax.set_xlabel("PSNR (dB, higher is better)")
        for i,v in enumerate(values): ax.text(v+.15,i,f"{v:.2f}",va="center",fontsize=9)
        ax.set_xlim(0,max(values)*1.16)
    fig.tight_layout();fig.savefig(OUT/"psnr_comparison.png",dpi=180,bbox_inches="tight");plt.close(fig)
    import pandas as pd
    stress=pd.read_csv(ROOT/"results/stress.csv")
    low=stress[stress.task=="lowlight"].groupby(["severity","method"]).psnr_db.mean().unstack()
    noise=stress[stress.task=="noise"].groupby(["severity","method"]).psnr_db.mean().unstack()
    fig,axes=plt.subplots(2,1,figsize=(8.5,9),sharex=False)
    low[["gamma","adaptive","Zero-DCE"]].plot(ax=axes[0],marker="o",linewidth=2)
    axes[0].set_title("Low-light severity: four unseen images",fontsize=14)
    axes[0].set_xlabel("Darkening exponent");axes[0].set_ylabel("PSNR (dB)")
    noise[["DnCNN","adaptive","BM3D"]].plot(ax=axes[1],marker="o",linewidth=2)
    axes[1].set_title("Noise severity: four unseen images",fontsize=14)
    axes[1].set_xlabel("Gaussian noise sigma");axes[1].set_ylabel("PSNR (dB)")
    for ax in axes:ax.grid(alpha=.25)
    fig.tight_layout();fig.savefig(OUT/"stress_comparison.png",dpi=180,bbox_inches="tight");plt.close(fig)
    ultra_results=pd.read_csv(ROOT/"results/ultra.csv")
    names={"development":["camera","coins","astronaut","coffee","public_square"],
           "challenge":["moon","chelsea","brick","grass"]}
    fig,axes=plt.subplots(2,1,figsize=(8.5,9))
    for ax,(group,images) in zip(axes,names.items()):
        frame=ultra_results[ultra_results.image.isin(images)].groupby(["sigma","method"]).psnr_db.mean().unstack()
        frame[["DnCNN","BM3D blind","Ultra 50/50"]].plot(ax=ax,marker="o",linewidth=2)
        ax.set_title(f"{group.title()} images · blind noise estimation",fontsize=14)
        ax.set_xlabel("Gaussian noise sigma");ax.set_ylabel("PSNR (dB)");ax.grid(alpha=.25)
    fig.tight_layout();fig.savefig(OUT/"ultra_comparison.png",dpi=180,bbox_inches="tight");plt.close(fig)


def c_upscale(image):
    import subprocess, tempfile
    with tempfile.TemporaryDirectory() as temp:
        src,dst=Path(temp)/"in.raw",Path(temp)/"out.raw"
        image.tofile(src)
        subprocess.run([str(ROOT/"c_baseline/baselines"),"bilinear",str(src),str(image.shape[1]),str(image.shape[0]),str(dst)],check=True,capture_output=True)
        return np.fromfile(dst,np.uint8).reshape(image.shape[0]*4,image.shape[1]*4)

if __name__=="__main__": main()
