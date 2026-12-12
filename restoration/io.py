from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = json.loads((ROOT / "configs/samples.json").read_text(encoding="utf-8"))

def checked_image(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("8-bit grayscale 2-D NumPy image required")
    if min(image.shape) < 2:
        raise ValueError("image must be at least 2×2")
    return image

def load_raw(path: str | Path, width: int, height: int) -> np.ndarray:
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    path = Path(path)
    data = np.fromfile(path, dtype=np.uint8)
    if data.size != width * height:
        raise ValueError(f"RAW size mismatch: {data.size} bytes, expected {width * height} ({width}×{height})")
    return data.reshape(height, width)

def load_sample(name: str) -> np.ndarray:
    sample = SAMPLES[name]
    return load_raw(ROOT / sample["path"], sample["width"], sample["height"])

def load_image(path: str | Path, width: int | None = None, height: int | None = None) -> np.ndarray:
    path = Path(path)
    if path.suffix.lower() == ".raw":
        if width is None or height is None:
            raise ValueError("RAW input needs width and height")
        return load_raw(path, width, height)
    return checked_image(np.asarray(Image.open(path).convert("L"), dtype=np.uint8))

def save_raw(path: str | Path, image: np.ndarray) -> None:
    checked_image(image).tofile(path)

def save_png(path: str | Path, image: np.ndarray) -> None:
    Image.fromarray(checked_image(image), mode="L").save(path)
