from __future__ import annotations
from dataclasses import dataclass, field
from functools import lru_cache
from time import perf_counter
import cv2
import numpy as np
import torch

from ai.models import DiagnosisNet, FusionNet, AdaptiveFusionNet
from ai.pretrained import (WEIGHTS, device, denoise_dncnn, denoise_drunet, denoise_restormer,
                           enhance_retinexformer, enhance_zero_dce, restore_preservation, upscale_edsr,
                           upscale_real_esrgan, upscale_swinir)
from .classical import bilateral, clahe, gamma_brighten, unsharp
from .io import checked_image
from .ultra import estimate_noise_sigma, ultra_denoise


@lru_cache(maxsize=1)
def diagnosis_model():
    model = DiagnosisNet()
    model.load_state_dict(torch.load(WEIGHTS / "diagnosis.pt", map_location="cpu", weights_only=True))
    return model.to(device()).eval()


@lru_cache(maxsize=2)
def fusion_model(kind: str):
    if kind not in {"noise", "lowlight"}: raise ValueError(kind)
    model = FusionNet()
    model.load_state_dict(torch.load(WEIGHTS / f"fusion_{kind}.pt", map_location="cpu", weights_only=True))
    return model.to(device()).eval()


@lru_cache(maxsize=2)
def adaptive_model(kind: str):
    if kind not in {"noise", "lowlight"}: raise ValueError(kind)
    model = AdaptiveFusionNet()
    model.load_state_dict(torch.load(WEIGHTS / f"adaptive_{kind}.pt", map_location="cpu", weights_only=True))
    return model.to(device()).eval()


def diagnose(image: np.ndarray) -> dict:
    checked_image(image)
    thumbnail = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(thumbnail.astype(np.float32)[None,None] / 255).to(device())
    with torch.inference_mode():
        p = diagnosis_model()(x).sigmoid()[0].cpu().tolist()
    return {"lowlight_probability": float(p[0]), "noise_probability": float(p[1]),
            "mean_brightness": float(image.mean())}


def _candidates(image: np.ndarray, kind: str) -> tuple[list[np.ndarray],list[str]]:
    if kind == "noise":
        names = ["input", "bilateral", "DnCNN"]
        candidates = [image, bilateral(image), denoise_dncnn(image)]
    elif kind == "lowlight":
        names = ["input", "gamma", "CLAHE"]
        candidates = [image, gamma_brighten(image, .5), clahe(image)]
    else: raise ValueError(kind)
    return candidates,names


def fuse(image: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    checked_image(image)
    candidates,names=_candidates(image,kind)
    h, w = image.shape
    out = np.empty_like(image)
    weights = np.empty((3,h,w), np.float32)
    model = fusion_model(kind)
    for y in range(0,h,256):
        for x in range(0,w,256):
            ys, xs = slice(y,min(y+256,h)), slice(x,min(x+256,w))
            inp = torch.from_numpy(image[ys,xs].astype(np.float32)[None,None]/255).to(device())
            can = torch.from_numpy(np.stack([a[ys,xs] for a in candidates]).astype(np.float32)[None]/255).to(device())
            with torch.inference_mode(): pred, wt = model(inp, can)
            out[ys,xs] = np.clip(np.rint(pred[0,0].cpu().numpy()*255),0,255).astype(np.uint8)
            weights[:,ys,xs] = wt[0].cpu().numpy()
    return out, weights, names


def adaptive_fuse(image: np.ndarray, kind: str) -> tuple[np.ndarray,np.ndarray,np.ndarray,list[str]]:
    checked_image(image)
    candidates,names=_candidates(image,kind)
    h,w=image.shape
    out=np.empty_like(image)
    weights=np.empty((3,h,w),np.float32)
    correction=np.empty((h,w),np.float32)
    model=adaptive_model(kind)
    for y in range(0,h,256):
        for x in range(0,w,256):
            ys,xs=slice(y,min(y+256,h)),slice(x,min(x+256,w))
            inp=torch.from_numpy(image[ys,xs].astype(np.float32)[None,None]/255).to(device())
            can=torch.from_numpy(np.stack([a[ys,xs] for a in candidates]).astype(np.float32)[None]/255).to(device())
            with torch.inference_mode(): pred,wt,res=model(inp,can)
            out[ys,xs]=np.clip(np.rint(pred[0,0].cpu().numpy()*255),0,255).astype(np.uint8)
            weights[:,ys,xs]=wt[0].cpu().numpy()
            correction[ys,xs]=res[0,0].cpu().numpy()
    return out,weights,correction,names


@dataclass
class Result:
    image: np.ndarray
    diagnosis: dict
    steps: list[str] = field(default_factory=list)
    weight_maps: dict[str,np.ndarray] = field(default_factory=dict)
    candidate_names: dict[str,list[str]] = field(default_factory=dict)
    correction_maps: dict[str,np.ndarray] = field(default_factory=dict)
    timing_seconds: dict[str,float] = field(default_factory=dict)


def restore(image: np.ndarray, mode: str = "recommended", lowlight: bool | None = None,
            noise: bool | None = None, sharpen: bool = False,
            upscale: str | None = None, preservation_strength: float = 1.0) -> Result:
    checked_image(image)
    if image.size > 1_500_000:
        raise ValueError("processing area exceeds 1.5 million pixels; select an ROI")
    if mode not in {"fast", "quality", "adaptive", "recommended", "confidence", "ultra", "joint", "drunet", "restormer", "retinexformer"}:
        raise ValueError("invalid processing mode")
    if mode == "ultra" and image.size > 512*512:
        raise ValueError("Ultra mode requires a processing area of at most 512×512 pixels; select an ROI")
    start = perf_counter()
    diagnosis = diagnose(image)
    result = Result(image.copy(), diagnosis)
    result.timing_seconds["diagnosis"] = perf_counter()-start
    if lowlight is None:
        do_dark = (True if mode == "retinexformer" else
                   diagnosis["lowlight_probability"] >= (.95 if mode == "confidence" else .5))
    else:
        do_dark = lowlight
    do_noise = diagnosis["noise_probability"] >= .5 if noise is None else noise
    joint_consumed_noise = False
    confidence_retinex = (mode == "confidence" and do_dark and
                          (lowlight is True or (lowlight is None and diagnosis["lowlight_probability"] >= .95)))
    base_mode = "recommended" if mode == "confidence" else mode
    # The learned correction model sees isolated Gaussian noise. When both
    # defects are present, use the original mixture, which better preserved
    # structure across the broader mixed-corruption stress suite.
    lowlight_mode = "quality" if (base_mode == "recommended" and do_dark and do_noise) or base_mode in {"drunet", "restormer"} else base_mode
    noise_mode = "quality" if base_mode == "recommended" and do_dark and do_noise else base_mode
    if do_dark:
        start = perf_counter()
        if mode == "retinexformer" or confidence_retinex:
            result.image = enhance_retinexformer(result.image, strength=preservation_strength)
            result.steps.append("Retinexformer · 고확신 자동 선택" if confidence_retinex else
                                "Retinexformer · 회색조 적응")
            joint_consumed_noise = do_noise
        elif mode == "joint":
            result.image, gate = restore_preservation(result.image, strength=preservation_strength,
                                                      strategy="repair")
            result.weight_maps["preservation_gate"] = gate[None]
            result.candidate_names["preservation_gate"] = ["잔차 적용 게이트"]
            result.steps.append("조명·잡음 공동 복원")
            joint_consumed_noise = do_noise
        elif lowlight_mode == "fast":
            result.image = enhance_zero_dce(result.image)
            result.steps.append("Zero-DCE")
        elif lowlight_mode in {"quality", "recommended", "ultra"}:
            result.image, weights, names = fuse(result.image, "lowlight")
            result.weight_maps["lowlight"] = weights
            result.candidate_names["lowlight"] = names
            result.steps.append("lowlight fusion")
        else:
            result.image,weights,correction,names=adaptive_fuse(result.image,"lowlight")
            result.weight_maps["lowlight"]=weights
            result.correction_maps["lowlight"]=correction
            result.candidate_names["lowlight"]=names
            result.steps.append("adaptive lowlight fusion")
        result.timing_seconds["lowlight"] = perf_counter()-start
    if do_noise and not joint_consumed_noise:
        start = perf_counter()
        if noise_mode in {"drunet", "joint", "retinexformer"}:
            result.diagnosis["estimated_noise_sigma"] = float(np.clip(estimate_noise_sigma(result.image), 0, 75))
            result.image = denoise_drunet(result.image, result.diagnosis["estimated_noise_sigma"])
            result.steps.append("DRUNet")
        elif noise_mode == "restormer":
            result.image = denoise_restormer(result.image)
            result.steps.append("Restormer")
        elif noise_mode == "fast":
            result.image = denoise_dncnn(result.image)
            result.steps.append("DnCNN")
        elif noise_mode == "ultra":
            result.image,used_sigma=ultra_denoise(result.image)
            result.diagnosis["estimated_noise_sigma"]=used_sigma
            result.steps.append("DnCNN + BM3D")
        elif noise_mode == "quality":
            result.image, weights, names = fuse(result.image, "noise")
            result.weight_maps["noise"] = weights
            result.candidate_names["noise"] = names
            result.steps.append("noise fusion")
        else:
            result.image,weights,correction,names=adaptive_fuse(result.image,"noise")
            result.weight_maps["noise"]=weights
            result.correction_maps["noise"]=correction
            result.candidate_names["noise"]=names
            result.steps.append("adaptive noise fusion")
        result.timing_seconds["noise"] = perf_counter()-start
    if sharpen:
        start = perf_counter()
        result.image = unsharp(result.image)
        result.steps.append("unsharp")
        result.timing_seconds["sharpen"] = perf_counter()-start
    if upscale:
        start = perf_counter()
        methods = {"EDSR": upscale_edsr, "Real-ESRGAN": upscale_real_esrgan, "SwinIR-S": upscale_swinir}
        if upscale not in methods: raise ValueError("upscale must be EDSR, Real-ESRGAN or SwinIR-S")
        result.image = methods[upscale](result.image)
        result.steps.append(upscale + " ×4")
        result.timing_seconds["upscale"] = perf_counter()-start
    result.timing_seconds["total"] = sum(result.timing_seconds.values())
    return result
