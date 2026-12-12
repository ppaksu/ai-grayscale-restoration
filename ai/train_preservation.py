"""Train the project-specific grayscale joint restorer on scene-disjoint data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ai.models import PreservationNet
from ai.pretrained import WEIGHTS, device
from ai.research_data import SPLITS, degrade, patches, source_hash


def examples(split: str, count: int, side: int, seed: int, strategy: str = "balanced"):
    rng = np.random.default_rng(seed)
    kinds = ("identity", "lowlight", "noise", "mixed") if strategy == "balanced" else ("lowlight", "mixed")
    inputs, targets, labels = [], [], []
    for index, (_, clean) in enumerate(patches(split, count, side, seed + 1)):
        # Each scene sees every corruption. Cycling by patch index alone
        # coupled source identity to corruption when split size was even.
        kind = kinds[(index // len(SPLITS[split])) % len(kinds)]
        inputs.append(degrade(clean, kind, rng))
        targets.append(clean)
        labels.append(kind)
    x = torch.from_numpy(np.stack(inputs).astype(np.float32)[:, None] / 255)
    y = torch.from_numpy(np.stack(targets).astype(np.float32)[:, None] / 255)
    return x, y, labels


def train(epochs: int, train_count: int, val_count: int, side: int,
          batch_size: int, output: Path, strategy: str = "balanced") -> dict:
    torch.manual_seed(20261211)
    np.random.seed(20261211)
    x, y, labels = examples("train", train_count, side, 311, strategy)
    vx, vy, vlabels = examples("validation", val_count, side, 711, strategy)
    net = PreservationNet().to(device())
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0007, weight_decay=0.0001)
    best = float("inf")
    best_epoch = 0
    history = []
    output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        net.train()
        total = 0.0
        for inds in torch.randperm(len(x)).split(batch_size):
            inp, target = x[inds].to(device()), y[inds].to(device())
            pred, gate = net(inp)
            identity = torch.tensor([labels[int(i)] == "identity" for i in inds], device=device())
            loss = F.l1_loss(pred, target)
            if strategy == "balanced" and identity.any():
                loss = loss + 2.0 * F.l1_loss(pred[identity], inp[identity]) + .05 * gate[identity].mean()
            loss = loss + .05 * F.l1_loss(pred[:, :, :, 1:] - pred[:, :, :, :-1],
                                         target[:, :, :, 1:] - target[:, :, :, :-1])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(inds)
        net.eval()
        with torch.inference_mode():
            val_error = 0.0
            by_kind: dict[str, list[float]] = {kind: [] for kind in set(vlabels)}
            for inds in torch.arange(len(vx)).split(batch_size):
                inp, target = vx[inds].to(device()), vy[inds].to(device())
                pred, _ = net(inp)
                errors = (pred - target).abs().flatten(1).mean(1).cpu().tolist()
                for i, error in zip(inds.tolist(), errors):
                    by_kind[vlabels[i]].append(error * 255)
                    val_error += error
        val_error = val_error / len(vx) * 255
        row = {"epoch": epoch + 1, "train_loss": total / len(x), "validation_mae": val_error,
               "validation_by_kind": {k: float(np.mean(v)) for k, v in by_kind.items()}}
        history.append(row)
        print(json.dumps(row), flush=True)
        selection = val_error + 1.5 * row["validation_by_kind"]["identity"] if strategy == "balanced" else val_error
        if selection < best:
            best, best_epoch = selection, epoch + 1
            torch.save(net.cpu().state_dict(), output)
            net.to(device())
    record = {"checkpoint": str(output.relative_to(WEIGHTS.parents[1])), "seed": 20261211,
              "strategy": strategy,
              "splits": {k: list(v) for k, v in SPLITS.items()},
              "source_sha256": {name: source_hash(name) for split in SPLITS.values() for name in split},
              "epochs": epochs, "train_patches": train_count, "validation_patches": val_count,
              "patch_side": side, "best_epoch": best_epoch,
              "best_selection_score": best,
              "history": history}
    output.with_suffix(".json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--train-patches", type=int, default=800)
    parser.add_argument("--val-patches", type=int, default=120)
    parser.add_argument("--side", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--strategy", choices=["balanced", "repair"], default="balanced")
    args = parser.parse_args()
    train(args.epochs, args.train_patches, args.val_patches, args.side, args.batch_size,
          WEIGHTS / ("preservation.pt" if args.strategy == "balanced" else "joint_repair.pt"), args.strategy)


if __name__ == "__main__":
    main()
