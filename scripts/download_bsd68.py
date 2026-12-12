"""Download the BSD68 test images from the FFDNet author's pinned repository.

Dataset files remain local under data/generated/ and are never bundled in git.
Check the source's usage terms before redistributing any images.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVISION = "e787f46df2f374ff3591186706229cb9a0591fea"
LISTING = f"https://api.github.com/repos/cszn/FFDNet/contents/testsets/BSD68?ref={REVISION}"
DEST = ROOT / "data/generated/BSD68"


def blob_sha(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=68)
    args = parser.parse_args()
    with urllib.request.urlopen(urllib.request.Request(LISTING, headers={"User-Agent": "research-eval"})) as response:
        listing = json.load(response)
    files = sorted((row for row in listing if row["name"].lower().endswith(".png")), key=lambda r: r["name"])
    if args.count < 1 or args.count > len(files):
        raise ValueError(f"count must be between 1 and {len(files)}")
    DEST.mkdir(parents=True, exist_ok=True)
    manifest = {"source": LISTING, "revision": REVISION, "images": []}
    for row in files[:args.count]:
        path = DEST / row["name"]
        raw = path.read_bytes() if path.exists() else b""
        if blob_sha(raw) != row["sha"]:
            url = f"https://raw.githubusercontent.com/cszn/FFDNet/{REVISION}/testsets/BSD68/{row['name']}"
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-eval"})) as response:
                raw = response.read()
            if blob_sha(raw) != row["sha"]:
                raise RuntimeError(f"upstream hash mismatch for {row['name']}")
            path.write_bytes(raw)
        manifest["images"].append({"name": row["name"], "git_blob_sha1": row["sha"],
                                   "sha256": hashlib.sha256(raw).hexdigest()})
        print(f"verified {row['name']}", flush=True)
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
