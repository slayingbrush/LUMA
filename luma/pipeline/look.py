from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from luma.utils.color import clamp01


@dataclass
class Look:
    exposure: float = 0.0
    contrast: float = 1.0
    saturation: float = 1.0
    warmth: float = 0.0
    tint: float = 0.0
    highlight_rolloff: float = 0.0
    shadow_lift: float = 0.0


def preset_look(name: str) -> Look:
    presets = {
        "neutral": Look(),
        "cinematic": Look(exposure=0.05, contrast=1.1, saturation=0.95, warmth=0.03, shadow_lift=0.03),
        "vivid": Look(exposure=0.02, contrast=1.05, saturation=1.15, warmth=0.02),
        "cool-night": Look(exposure=-0.08, contrast=1.08, saturation=0.9, warmth=-0.06, tint=0.02),
    }
    return presets.get(name, presets["neutral"])


def save_look(look: Look, path: str | Path) -> None:
    Path(path).write_text(json.dumps(asdict(look), indent=2))


def load_look(path: str | Path) -> Look:
    payload = json.loads(Path(path).read_text())
    return Look(**payload)


def apply_look(rgb: np.ndarray, look: Look) -> np.ndarray:
    out = rgb.copy()
    out = out * (2.0 ** look.exposure)
    out = (out - 0.5) * look.contrast + 0.5
    gray = out.mean(axis=-1, keepdims=True)
    out = gray + (out - gray) * look.saturation
    out[..., 0] = out[..., 0] + look.warmth * 0.5 + look.tint * 0.2
    out[..., 2] = out[..., 2] - look.warmth * 0.5
    if look.highlight_rolloff > 0:
        th = 0.75
        hi = np.clip((out - th) / (1 - th), 0, 1)
        out = out - hi * look.highlight_rolloff * 0.15
    if look.shadow_lift > 0:
        sh = np.clip((0.25 - out) / 0.25, 0, 1)
        out = out + sh * look.shadow_lift * 0.1
    return clamp01(out)
