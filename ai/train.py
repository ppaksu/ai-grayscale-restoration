"""Train the project-specific diagnosis and pixel-wise fusion models.

Training sources are Pentagon and Snow; Lena is held out for validation and
benchmarking. Synthetic corruption seeds are fixed for reproducibility.
"""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from ai.models import DiagnosisNet, FusionNet
from ai.pretrained import device, denoise_dncnn
from restoration.classical import bilateral, clahe, gamma_brighten
from restoration.io import ROOT, load_sample


def patches(images: list[np.ndarray], count: int, side: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        image = images[int(rng.integers(len(images)))]
        h, w = image.shape
        y, x = int(rng.integers(h-side+1)), int(rng.integers(w-side+1))
        patch = image[y:y+side, x:x+side].copy()
        if rng.random() < .5:
            patch = np.fliplr(patch).copy()
        out.append(patch)
    return out


def corrupt(clean: np.ndarray, dark: bool, noisy: bool, rng: np.random.Generator) -> np.ndarray:
    x = clean.astype(np.float32) / 255
    if dark:
        x = np.power(x, float(rng.uniform(1.7, 2.6))) * float(rng.uniform(.6, .85))
    if noisy:
        x += rng.normal(0, float(rng.uniform(15, 30)) / 255, x.shape)
    return np.clip(np.rint(x * 255), 0, 255).astype(np.uint8)


def tensor(images: list[np.ndarray]) -> torch.Tensor:
    return torch.from_numpy(np.stack(images).astype(np.float32)[:, None] / 255)


def train_diagnosis(train: list[np.ndarray], validation: list[np.ndarray], out: Path, epochs: int) -> dict:
    rng = np.random.default_rng(20261211)
    def make(clean_patches):
        xs, ys = [], []
        for p in clean_patches:
            dark, noisy = bool(rng.integers(2)), bool(rng.integers(2))
            xs.append(cv2.resize(corrupt(p, dark, noisy, rng), (64, 64)))
            ys.append([float(dark), float(noisy)])
        return tensor(xs), torch.tensor(ys, dtype=torch.float32)
    x, y = make(train)
    vx, vy = make(validation)
    net = DiagnosisNet().to(device())
    optimizer = torch.optim.Adam(net.parameters(), lr=.002)
    for _ in range(epochs):
        net.train()
        for inds in torch.randperm(len(x)).split(32):
            pred = net(x[inds].to(device()))
            loss = F.binary_cross_entropy_with_logits(pred, y[inds].to(device()))
            optimizer.zero_grad(); loss.backward(); optimizer.step()
    net.eval()
    with torch.inference_mode():
        pred = net(vx.to(device())).sigmoid().cpu()
    torch.save(net.cpu().state_dict(), out / "diagnosis.pt")
    return {"validation_accuracy_dark": float(((pred[:,0]>.5)==(vy[:,0]>.5)).float().mean()),
            "validation_accuracy_noise": float(((pred[:,1]>.5)==(vy[:,1]>.5)).float().mean()),
            "validation_count": len(vx)}


def fusion_examples(clean_patches: list[np.ndarray], kind: str, seed: int):
    rng = np.random.default_rng(seed)
    inputs, candidates, targets = [], [], []
    for clean in clean_patches:
        if kind == "noise":
            sigma = float(rng.choice([0, 3, 8, 15, 25, 40]))
            degraded = np.clip(np.rint(clean.astype(np.float32) + rng.normal(0,sigma,clean.shape)),0,255).astype(np.uint8)
        else:
            gamma = float(rng.uniform(1.1,3.2))
            gain = float(rng.uniform(.55,1.0))
            degraded = np.clip(np.rint((clean/255.0)**gamma*gain*255),0,255).astype(np.uint8)
        if kind == "noise":
            options = [degraded, bilateral(degraded), denoise_dncnn(degraded)]
        else:
            options = [degraded, gamma_brighten(degraded, .5), clahe(degraded)]
        inputs.append(degraded)
        candidates.append(np.stack(options))
        targets.append(clean)
    return tensor(inputs), torch.from_numpy(np.stack(candidates).astype(np.float32)/255), tensor(targets)


def train_fusion(kind: str, train: list[np.ndarray], validation: list[np.ndarray], out: Path, epochs: int) -> dict:
    x, c, y = fusion_examples(train, kind, 412 if kind == "noise" else 413)
    vx, vc, vy = fusion_examples(validation, kind, 712 if kind == "noise" else 713)
    net = FusionNet().to(device())
    optimizer = torch.optim.Adam(net.parameters(), lr=.001)
    for _ in range(epochs):
        net.train()
        for inds in torch.randperm(len(x)).split(12):
            pred, _ = net(x[inds].to(device()), c[inds].to(device()))
            loss = F.l1_loss(pred, y[inds].to(device()))
            optimizer.zero_grad(); loss.backward(); optimizer.step()
    net.eval()
    with torch.inference_mode():
        pred, weights = net(vx.to(device()), vc.to(device()))
        mae = F.l1_loss(pred, vy.to(device())).item() * 255
        candidate_mae = [F.l1_loss(vc[:,i:i+1], vy).item()*255 for i in range(3)]
        mean_weights = weights.mean(dim=(0,2,3)).cpu().tolist()
    torch.save(net.cpu().state_dict(), out / f"fusion_{kind}.pt")
    return {"validation_mae": mae, "candidate_mae": candidate_mae,
            "mean_weights": mean_weights, "validation_count": len(vx)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--train-patches", type=int, default=120)
    parser.add_argument("--val-patches", type=int, default=30)
    args = parser.parse_args()
    torch.manual_seed(20261211)
    np.random.seed(20261211)
    random.seed(20261211)
    out = ROOT / "ai/checkpoints"; out.mkdir(parents=True, exist_ok=True)
    training_sources = [load_sample("Pentagon"), load_sample("Snow")]
    validation_sources = [load_sample("Lena")]
    train = patches(training_sources, args.train_patches, 64, 14)
    val = patches(validation_sources, args.val_patches, 64, 15)
    metrics = {"sources": {"train": ["Pentagon", "Snow"], "validation": ["Lena"]},
               "seed": 20261211, "epochs": args.epochs,
               "diagnosis": train_diagnosis(train, val, out, args.epochs)}
    print("diagnosis", metrics["diagnosis"], flush=True)
    for kind in ("noise", "lowlight"):
        metrics[f"fusion_{kind}"] = train_fusion(kind, train, val, out, args.epochs)
        print(kind, metrics[f"fusion_{kind}"], flush=True)
    (out / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

if __name__ == "__main__": main()
