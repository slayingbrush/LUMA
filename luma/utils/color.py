from __future__ import annotations

import numpy as np


def clamp01(img: np.ndarray) -> np.ndarray:
    return np.clip(img, 0.0, 1.0)


def rgb_to_luma(rgb: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb[..., 0]) + (0.7152 * rgb[..., 1]) + (0.0722 * rgb[..., 2])


def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 0.564 * (b - y) + 0.5
    cr = 0.713 * (r - y) + 0.5
    return np.stack([y, cb, cr], axis=-1)


def skin_mask(rgb: np.ndarray) -> np.ndarray:
    ycbcr = rgb_to_ycbcr(rgb)
    cb = ycbcr[..., 1]
    cr = ycbcr[..., 2]
    return (cb >= 0.30) & (cb <= 0.62) & (cr >= 0.36) & (cr <= 0.68)
