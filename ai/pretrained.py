from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from typing import Callable
import numpy as np
import torch
from torch.nn import functional as F
from .models import DnCNNBlind, ZeroDCE, PreservationNet

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "ai/checkpoints"

def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def _load(model: torch.nn.Module, path: Path) -> torch.nn.Module:
    if not path.exists(): raise FileNotFoundError(f"missing model weight: {path}; run scripts/download_models.py")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device()).eval()

@lru_cache(maxsize=1)
def dncnn() -> torch.nn.Module:
    return _load(DnCNNBlind(), WEIGHTS / "dncnn_gray_blind.pth")

@lru_cache(maxsize=1)
def zero_dce() -> torch.nn.Module:
    return _load(ZeroDCE(), WEIGHTS / "zero_dce_epoch99.pth")

@lru_cache(maxsize=1)
def edsr() -> torch.nn.Module:
    from torchsr.models import edsr_baseline
    return _load(edsr_baseline(scale=4, pretrained=False), WEIGHTS / "edsr64_x4.pt")

@lru_cache(maxsize=1)
def real_esrgan() -> torch.nn.Module:
    from spandrel import ModelLoader
    path = WEIGHTS / "RealESRGAN_x4plus.pth"
    if not path.exists(): raise FileNotFoundError(f"missing model weight: {path}")
    return ModelLoader().load_from_file(str(path)).to(device()).eval()


@lru_cache(maxsize=1)
def drunet() -> torch.nn.Module:
    from spandrel import ModelLoader
    path = WEIGHTS / "drunet_gray.pth"
    if not path.exists():
        raise FileNotFoundError(f"missing model weight: {path}; run scripts/download_models.py --research")
    state = torch.load(path, map_location="cpu", weights_only=True)
    # Spandrel's descriptor fixes sigma to 15/255. Use its verified network
    # directly so that the experiment can supply the actual sigma map.
    return ModelLoader().load_from_state_dict(state).model.to(device()).eval()


@lru_cache(maxsize=1)
def restormer_gray() -> torch.nn.Module:
    from .vendor.restormer_arch import Restormer
    model = Restormer(inp_channels=1, out_channels=1, dim=48,
                      num_blocks=[4, 6, 6, 8], num_refinement_blocks=4,
                      heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
                      bias=False, LayerNorm_type="BiasFree", dual_pixel_task=False)
    path = WEIGHTS / "restormer_gray_blind.pth"
    if not path.exists():
        raise FileNotFoundError(f"missing model weight: {path}; run scripts/download_models.py --research")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["params"], strict=True)
    return model.to(device()).eval()


@lru_cache(maxsize=1)
def swinir_s() -> torch.nn.Module:
    from spandrel import ModelLoader
    path = WEIGHTS / "swinir_s_x4.pth"
    if not path.exists():
        raise FileNotFoundError(f"missing model weight: {path}; run scripts/download_models.py --research")
    state = torch.load(path, map_location="cpu", weights_only=True)
    return ModelLoader().load_from_state_dict(state).to(device()).eval()


@lru_cache(maxsize=1)
def retinexformer_lolv2() -> torch.nn.Module:
    from spandrel import ModelLoader
    path = WEIGHTS / "retinexformer_lolv2_real.pth"
    if not path.exists():
        raise FileNotFoundError(f"missing model weight: {path}; run scripts/download_models.py --research")
    state = torch.load(path, map_location="cpu", weights_only=True)["params"]
    return ModelLoader().load_from_state_dict(state).to(device()).eval()


@lru_cache(maxsize=1)
def preservation() -> torch.nn.Module:
    return _load(PreservationNet(), WEIGHTS / "preservation.pt")


@lru_cache(maxsize=1)
def joint_repair() -> torch.nn.Module:
    return _load(PreservationNet(), WEIGHTS / "joint_repair.pt")


@lru_cache(maxsize=1)
def joint_real() -> torch.nn.Module:
    return _load(PreservationNet(), WEIGHTS / "joint_real.pt")

def _image_tensor(image: np.ndarray, rgb: bool = False) -> torch.Tensor:
    x = torch.from_numpy(image.astype(np.float32) / 255.0)[None, None]
    if rgb: x = x.repeat(1, 3, 1, 1)
    return x.to(device())

def _to_gray_u8(output: torch.Tensor) -> np.ndarray:
    output = output.detach().float().cpu().clamp(0, 1)
    if output.shape[1] == 3:
        output = 0.299 * output[:, 0:1] + 0.587 * output[:, 1:2] + 0.114 * output[:, 2:3]
    return np.clip(np.round(output[0, 0].numpy() * 255), 0, 255).astype(np.uint8)

def tiled_inference(image: np.ndarray, model: torch.nn.Module, scale: int = 1, rgb: bool = False,
                    tile: int = 192, overlap: int = 16, multiple: int = 1) -> np.ndarray:
    """Process large images without holding full feature maps in memory."""
    h, w = image.shape
    result = np.empty((h * scale, w * scale), dtype=np.uint8)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y0=max(0,y-overlap);x0=max(0,x-overlap)
            y1=min(h,y+tile+overlap);x1=min(w,x+tile+overlap)
            patch=image[y0:y1,x0:x1]
            inp = _image_tensor(patch, rgb=rgb)
            if multiple > 1:
                pad_h = (-inp.shape[-2]) % multiple
                pad_w = (-inp.shape[-1]) % multiple
                inp = F.pad(inp, (0, pad_w, 0, pad_h), mode="replicate")
            with torch.inference_mode():
                pred = model(inp)
            pred = pred[..., :patch.shape[0]*scale, :patch.shape[1]*scale]
            output=_to_gray_u8(pred)
            oy0=(y-y0)*scale;ox0=(x-x0)*scale
            oh=min(tile,h-y)*scale;ow=min(tile,w-x)*scale
            result[y*scale:y*scale+oh,x*scale:x*scale+ow]=output[oy0:oy0+oh,ox0:ox0+ow]
    return result

def denoise_dncnn(image: np.ndarray) -> np.ndarray:
    return tiled_inference(image, dncnn(), tile=256, overlap=24)

def enhance_zero_dce(image: np.ndarray) -> np.ndarray:
    return tiled_inference(image, zero_dce(), rgb=True, tile=256, overlap=24)

def upscale_edsr(image: np.ndarray) -> np.ndarray:
    return tiled_inference(image, edsr(), scale=4, rgb=True, tile=128, overlap=12)

def upscale_real_esrgan(image: np.ndarray) -> np.ndarray:
    return tiled_inference(image, real_esrgan(), scale=4, rgb=True, tile=96, overlap=12)


def denoise_drunet(image: np.ndarray, sigma: float | None = None) -> np.ndarray:
    from restoration.ultra import estimate_noise_sigma
    level = float(np.clip(estimate_noise_sigma(image) if sigma is None else sigma, 0, 75))
    network = drunet()
    class WithNoiseMap(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            noise_map = torch.full_like(x, level / 255)
            return network(torch.cat([x, noise_map], dim=1))
    return tiled_inference(image, WithNoiseMap(), tile=192, overlap=24, multiple=8)


def denoise_restormer(image: np.ndarray) -> np.ndarray:
    return tiled_inference(image, restormer_gray(), tile=192, overlap=24, multiple=8)


def upscale_swinir(image: np.ndarray) -> np.ndarray:
    return tiled_inference(image, swinir_s(), scale=4, rgb=True, tile=96, overlap=16, multiple=8)


def enhance_retinexformer(image: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """RGB model adapted to grayscale with an exact user-controlled identity path."""
    if not 0 <= strength <= 1:
        raise ValueError("Retinexformer strength must be between 0 and 1")
    if strength == 0:
        return image.copy()
    if image.size > 300_000:
        candidate = tiled_inference(image, retinexformer_lolv2(), rgb=True,
                                    tile=512, overlap=32, multiple=8)
    else:
        inp = _image_tensor(image, rgb=True)
        h, w = image.shape
        inp = F.pad(inp, (0, (-w) % 8, 0, (-h) % 8), mode="replicate")
        with torch.inference_mode():
            pred = retinexformer_lolv2()(inp)
        candidate = _to_gray_u8(pred[..., :h, :w])
    if strength == 1:
        return candidate
    return np.clip(np.rint(image.astype(np.float32) + strength *
                          (candidate.astype(np.float32) - image)), 0, 255).astype(np.uint8)


def restore_preservation(image: np.ndarray, strength: float = 1.0,
                         strategy: str = "balanced") -> tuple[np.ndarray, np.ndarray]:
    if not 0 <= strength <= 1.5:
        raise ValueError("strength must be between 0 and 1.5")
    if strategy not in {"balanced", "repair", "real"}:
        raise ValueError("strategy must be balanced, repair or real")
    model = {"balanced": preservation, "repair": joint_repair, "real": joint_real}[strategy]()
    h, w = image.shape
    stats = (float(image.mean()) / 255, float(image.std()) / 255)
    if image.size <= 512 * 512:
        with torch.inference_mode():
            pred, gate = model(_image_tensor(image), strength=strength, global_stats=stats)
        return _to_gray_u8(pred), gate[0, 0].float().cpu().numpy()
    out = np.empty_like(image)
    gates = np.empty((h, w), dtype=np.float32)
    for y in range(0, h, 192):
        for x in range(0, w, 192):
            y0, x0 = max(0, y-24), max(0, x-24)
            y1, x1 = min(h, y+216), min(w, x+216)
            inp = _image_tensor(image[y0:y1, x0:x1])
            with torch.inference_mode():
                pred, gate = model(inp, strength=strength, global_stats=stats)
            oh, ow = min(192, h-y), min(192, w-x)
            out[y:y+oh, x:x+ow] = _to_gray_u8(pred)[y-y0:y-y0+oh, x-x0:x-x0+ow]
            gates[y:y+oh, x:x+ow] = gate[0, 0, y-y0:y-y0+oh, x-x0:x-x0+ow].float().cpu().numpy()
    return out, gates
