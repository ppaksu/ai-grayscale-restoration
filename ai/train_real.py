"""Fine-tune the joint grayscale restorer on actual paired LOL-v2 Real data."""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from torch.nn import functional as F

from ai.models import PreservationNet
from ai.pretrained import WEIGHTS, device
from ai.real_data import DATA, SEED, load_pair, split_digest, split_names


def crop_pairs(pairs: list[tuple[np.ndarray, np.ndarray]], count: int,
               side: int, seed: int, augment: bool) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    lows, highs = [], []
    for index in range(count):
        low, high = pairs[index % len(pairs)]
        h, w = low.shape
        if min(h, w) < side:
            raise ValueError("patch side exceeds paired image dimensions")
        y = int(rng.integers(h - side + 1))
        x = int(rng.integers(w - side + 1))
        a, b = low[y:y+side, x:x+side], high[y:y+side, x:x+side]
        if augment and rng.random() < .5:
            a, b = np.fliplr(a), np.fliplr(b)
        if augment and rng.random() < .5:
            a, b = np.flipud(a), np.flipud(b)
        lows.append(np.ascontiguousarray(a))
        highs.append(np.ascontiguousarray(b))
    to_tensor = lambda z: torch.from_numpy(np.stack(z).astype(np.float32)[:, None] / 255)
    return to_tensor(lows), to_tensor(highs)


def train(epochs: int, train_patches: int, val_patches: int, side: int,
          batch_size: int, learning_rate: float) -> dict:
    torch.manual_seed(SEED)
    splits = split_names()
    manifest = json.loads((DATA / "manifest.json").read_text())
    gt_hash = {item["name"]: item["gt_sha256"] for item in manifest["splits"]["Train"]}
    train_pairs = [load_pair(name, "train") for name in splits["train"]]
    representatives = {}
    for name in splits["validation"]:
        representatives.setdefault(gt_hash[name], name)
    val_pairs = [load_pair(name, "validation") for name in representatives.values()]
    vx, vy = crop_pairs(val_pairs, val_patches, side, SEED + 1, False)
    model = PreservationNet()
    model.load_state_dict(torch.load(WEIGHTS / "joint_repair.pt", map_location="cpu", weights_only=True))
    model = model.to(device())
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=.0001)
    best, best_epoch, history = float("inf"), 0, []
    target_path = WEIGHTS / "joint_real.pt"
    model.eval()
    with torch.inference_mode():
        baseline_total = 0.0
        for inds in torch.arange(len(vx)).split(batch_size):
            pred, _ = model(vx[inds].to(device()))
            baseline_total += F.l1_loss(pred, vy[inds].to(device()), reduction="sum").item()
    baseline_mae = baseline_total / vy.numel() * 255
    print(json.dumps({"epoch": 0, "validation_mae": baseline_mae}), flush=True)
    for epoch in range(epochs):
        x, y = crop_pairs(train_pairs, train_patches, side, SEED + 100 + epoch, True)
        model.train()
        train_total = 0.0
        for inds in torch.randperm(len(x)).split(batch_size):
            inp, target = x[inds].to(device()), y[inds].to(device())
            pred, _ = model(inp)
            edge = F.l1_loss(pred[:, :, :, 1:] - pred[:, :, :, :-1],
                             target[:, :, :, 1:] - target[:, :, :, :-1])
            loss = F.l1_loss(pred, target) + .05 * edge
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_total += float(loss.detach()) * len(inds)
        model.eval()
        with torch.inference_mode():
            total = 0.0
            for inds in torch.arange(len(vx)).split(batch_size):
                pred, _ = model(vx[inds].to(device()))
                total += F.l1_loss(pred, vy[inds].to(device()), reduction="sum").item()
        mae = total / vy.numel() * 255
        row = {"epoch": epoch + 1, "train_loss": train_total / len(x), "validation_mae": mae}
        history.append(row)
        print(json.dumps(row), flush=True)
        if mae < best:
            best, best_epoch = mae, epoch + 1
            torch.save(model.cpu().state_dict(), target_path)
            model.to(device())
    record = {"source_mirror": "https://huggingface.co/datasets/okhater/lolv2-real",
              "source_manifest": str((DATA / "manifest.json").relative_to(DATA.parents[2])),
              "split_sha256": split_digest(), "split_counts": {k: len(v) for k, v in splits.items()},
              "validation_scene_count": len(val_pairs),
              "split_names": splits, "seed": SEED, "epochs": epochs,
              "train_patches_per_epoch": train_patches, "validation_patches": val_patches,
              "patch_side": side, "batch_size": batch_size, "learning_rate": learning_rate,
              "initialized_from": "ai/checkpoints/joint_repair.pt",
              "baseline_validation_mae": baseline_mae,
              "best_epoch": best_epoch, "best_validation_mae": best, "history": history}
    target_path.with_suffix(".json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--train-patches", type=int, default=2480)
    parser.add_argument("--val-patches", type=int, default=138)
    parser.add_argument("--side", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=.0001)
    args = parser.parse_args()
    train(args.epochs, args.train_patches, args.val_patches, args.side,
          args.batch_size, args.learning_rate)


if __name__ == "__main__":
    main()
