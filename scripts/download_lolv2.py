"""Fetch a pinned local academic copy of the paired LOL-v2 Real images.

The images are excluded from git and must not be bundled with the submission.
The Hugging Face repository is a mirror, not the dataset authors' repository.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/generated/LOLv2_Real"
REPO = "okhater/lolv2-real"
REVISION = "db2979107f7c22d372c6e4f1b06fd6203069af0a"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["all", "train", "test"], default="all")
    args = parser.parse_args()
    patterns = (["Train/*/*.png"] if args.split == "train" else
                ["Test/*/*.png"] if args.split == "test" else ["Train/*/*.png", "Test/*/*.png"])
    snapshot_download(repo_id=REPO, repo_type="dataset", revision=REVISION,
                      allow_patterns=patterns, local_dir=DEST, max_workers=12)
    manifest = {"source_mirror": f"https://huggingface.co/datasets/{REPO}/tree/{REVISION}",
                "original_dataset": "https://github.com/flyywh/CVPR-2020-Semi-Low-Light",
                "revision": REVISION, "splits": {}}
    for split, expected in (("Train", 689), ("Test", 100)):
        inp = {p.name: p for p in sorted((DEST / split / "Input").glob("*.png"))}
        gt = {p.name: p for p in sorted((DEST / split / "GT").glob("*.png"))}
        if not inp and not gt:
            continue
        if inp.keys() != gt.keys() or len(inp) != expected:
            raise RuntimeError(f"{split} is incomplete: {len(inp)} inputs, {len(gt)} references")
        manifest["splits"][split] = [
            {"name": name, "input_sha256": sha256(inp[name]), "gt_sha256": sha256(gt[name])}
            for name in sorted(inp)
        ]
        print(f"verified {split}: {len(inp)} pairs", flush=True)
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
