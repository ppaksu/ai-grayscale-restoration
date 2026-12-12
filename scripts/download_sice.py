"""Download a pinned SICE test subset for cross-dataset grayscale evaluation.

Every available test scene is included, using its label and the predetermined
low1 exposure. Original images stay in ignored data/generated/ only.
"""
from __future__ import annotations

import hashlib
import json

from huggingface_hub import snapshot_download

from restoration.io import ROOT

REPO = "okhater/SICE"
REVISION = "1a65a70ad5ae9feef5f8402dfa42347652ce1f2c"
DEST = ROOT / "data/generated/SICE"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    snapshot_download(repo_id=REPO, repo_type="dataset", revision=REVISION,
                      allow_patterns=["test/samples/*/label.jpg", "test/samples/*/low1.jpg"],
                      local_dir=DEST, max_workers=12)
    folders = sorted((DEST / "test/samples").glob("sample_*"),
                     key=lambda p: int(p.name.split("_")[-1]))
    if len(folders) != 47:
        raise RuntimeError(f"expected 47 SICE test scenes, got {len(folders)}")
    records = []
    for folder in folders:
        label, low = folder / "label.jpg", folder / "low1.jpg"
        if not label.is_file() or not low.is_file():
            raise RuntimeError(f"incomplete SICE pair: {folder.name}")
        records.append({"scene": folder.name, "label_sha256": sha256(label),
                        "low1_sha256": sha256(low)})
    payload = {"source_mirror": f"https://huggingface.co/datasets/{REPO}/tree/{REVISION}",
               "revision": REVISION, "exposure": "low1.jpg", "count": len(records),
               "scenes": records}
    (DEST / "manifest.json").write_text(json.dumps(payload, indent=2))
    print(f"verified {len(records)} SICE test pairs")


if __name__ == "__main__":
    main()
