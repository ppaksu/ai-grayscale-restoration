"""Download public pretrained weights with SHA-256 verification."""
from __future__ import annotations
import argparse
import hashlib
import urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/"ai/checkpoints"
MODELS={
    "dncnn_gray_blind.pth": (
        "https://github.com/cszn/KAIR/releases/download/v1.0/dncnn_gray_blind.pth",
        "cc2ac7fa2f248a7f7a3da414a848326634511ec8b5adb7799e857ed788067bfe"),
    "zero_dce_epoch99.pth": (
        "https://raw.githubusercontent.com/Li-Chongyi/Zero-DCE/master/Zero-DCE_code/snapshots/Epoch99.pth",
        "a4395acb874f320375d9704997cef874eaaaaa26a1777ceb29a92b70f74c3612"),
    "edsr64_x4.pt": (
        "https://github.com/Coloquinte/torchSR/releases/download/v1.0.3/edsr64_x4.pt",
        "b5c8560326a44ca72f92ecb360f24655e2f0f914ce9656213319e07c515e2a2e"),
    "RealESRGAN_x4plus.pth": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"),
}
RESEARCH_MODELS = {
    "drunet_gray.pth": (
        "https://github.com/cszn/KAIR/releases/download/v1.0/drunet_gray.pth",
        "e27fb29456732c604c8ee3ac3e92ecadd2a7a4e36a8be675e92ebbf93a240de4"),
    "restormer_gray_blind.pth": (
        "https://github.com/swz30/Restormer/releases/download/v1.0/gaussian_gray_denoising_blind.pth",
        "4d3ab68b4e0e205c37c8cd3d8bb049d951baa6461e3b4dde6bb02b7f1f34deeb"),
    "swinir_s_x4.pth": (
        "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/002_lightweightSR_DIV2K_s64w8_SwinIR-S_x4.pth",
        "09fad24e32ae62722e1a055efde9921328f4137981bab0a42a4a3a806306c58e"),
    "retinexformer_lolv2_real.pth": (
        "https://huggingface.co/CaiYuanhao/Retinexformer/resolve/69323474fda0a3448af63935f079570e69b91abb/LOL_v2_real.pth",
        "539bd16c4da6179e45616329f249c4672951b1045193428e1d042c50d4b65a0b"),
}

def sha256(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--research", action="store_true", help="include DRUNet, Restormer, SwinIR-S, and Retinexformer")
    args = parser.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    models = MODELS | (RESEARCH_MODELS if args.research else {})
    for name,(url,expected) in models.items():
        path=DEST/name
        if path.exists() and sha256(path)==expected:
            print(f"verified {name}")
            continue
        temp=path.with_suffix(path.suffix+".part")
        print(f"downloading {name}...")
        urllib.request.urlretrieve(url,temp)
        if sha256(temp)!=expected:
            temp.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 mismatch for {name}")
        temp.replace(path)
        print(f"verified {name}")

if __name__=="__main__": main()
