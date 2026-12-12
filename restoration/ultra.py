"""High-quality blind denoising with complementary model consensus."""
from __future__ import annotations
import numpy as np

from ai.pretrained import denoise_dncnn
from .classical import bm3d_denoise
from .io import checked_image


def estimate_noise_sigma(image: np.ndarray) -> float:
    """Robust HH-wavelet MAD estimate in 8-bit pixel units.

    Diagonal differences suppress smooth signal. Textured scenes and clipped
    pixels can still bias this estimate, so expose it in the UI.
    """
    checked_image(image)
    h,w=image.shape
    x=image[:h//2*2,:w//2*2].astype(np.float32)
    hh=(x[0::2,0::2]-x[0::2,1::2]-x[1::2,0::2]+x[1::2,1::2])*.5
    return float(np.median(np.abs(hh))/.67448975)


def ultra_denoise(image: np.ndarray, sigma: float | None = None, bm3d_weight: float = .5) -> tuple[np.ndarray,float]:
    checked_image(image)
    if not 0<=bm3d_weight<=1:
        raise ValueError("bm3d_weight must be between zero and one")
    deep=denoise_dncnn(image).astype(np.float32)
    if sigma is None:
        wavelet=estimate_noise_sigma(image)
        residual=np.median(np.abs(image.astype(np.float32)-deep))/.67448975
        used_sigma=float(np.clip((wavelet+residual)/2,1,60))
    else:
        used_sigma=float(np.clip(sigma,1,60))
    classical=bm3d_denoise(image,used_sigma).astype(np.float32)
    out=np.clip(np.rint((1-bm3d_weight)*deep+bm3d_weight*classical),0,255).astype(np.uint8)
    return out,used_sigma
