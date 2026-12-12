from __future__ import annotations
import cv2
import numpy as np
from .io import checked_image

def histogram_specification(image: np.ndarray) -> np.ndarray:
    """Original assignment 2-1 target CDF: F(i)=(i/255)^2."""
    image = checked_image(image)
    hist = np.bincount(image.ravel(), minlength=256)
    cdf = hist.cumsum() / image.size
    target = (np.arange(256, dtype=np.float64) / 255.0) ** 2
    lut = np.argmin(np.abs(cdf[:, None] - target[None, :]), axis=1).astype(np.uint8)
    return lut[image]

def mean_filter(image: np.ndarray, window: int = 21, preserve_border: bool = True) -> np.ndarray:
    checked_image(image)
    if window < 1 or window % 2 != 1:
        raise ValueError("window must be a positive odd integer")
    result = cv2.blur(image, (window, window), borderType=cv2.BORDER_REFLECT_101)
    if preserve_border:
        edge = window // 2
        if edge:
            result[:edge] = image[:edge]
            result[-edge:] = image[-edge:]
            result[:, :edge] = image[:, :edge]
            result[:, -edge:] = image[:, -edge:]
    return result

def unsharp(image: np.ndarray, amount: float = 0.3, window: int = 5) -> np.ndarray:
    checked_image(image)
    if amount < 0 or window < 1 or window % 2 != 1:
        raise ValueError("amount must be nonnegative and window positive odd")
    smooth = cv2.blur(image, (window, window), borderType=cv2.BORDER_REFLECT_101)
    return np.clip(image.astype(np.float32) + amount * (image.astype(np.float32) - smooth), 0, 255).round().astype(np.uint8)

def gamma_brighten(image: np.ndarray, gamma: float = 0.6) -> np.ndarray:
    checked_image(image)
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    lut = np.round(255 * (np.arange(256) / 255.0) ** gamma).astype(np.uint8)
    return lut[image]

def clahe(image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    checked_image(image)
    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(image)

def bilateral(image: np.ndarray, sigma_color: float = 25.0) -> np.ndarray:
    checked_image(image)
    return cv2.bilateralFilter(image, d=5, sigmaColor=sigma_color, sigmaSpace=3)

def gaussian(image: np.ndarray) -> np.ndarray:
    checked_image(image)
    return cv2.GaussianBlur(image, (5, 5), 0.8)

def bm3d_denoise(image: np.ndarray, sigma: float = 25.0) -> np.ndarray:
    checked_image(image)
    from bm3d import bm3d
    result = bm3d(image.astype(np.float32) / 255.0, sigma_psd=sigma / 255.0)
    return np.clip(np.round(result * 255), 0, 255).astype(np.uint8)

def resize_x4(image: np.ndarray, method: str = "bicubic") -> np.ndarray:
    checked_image(image)
    interpolation = {"bilinear": cv2.INTER_LINEAR, "bicubic": cv2.INTER_CUBIC}[method]
    return cv2.resize(image, (4 * image.shape[1], 4 * image.shape[0]), interpolation=interpolation)

def center_crop(image: np.ndarray, size: int = 512) -> np.ndarray:
    checked_image(image)
    h, w = image.shape
    side = min(size, h, w)
    y = (h - side) // 2; x = (w - side) // 2
    return image[y:y+side, x:x+side].copy()
