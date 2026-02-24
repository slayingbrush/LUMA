from __future__ import annotations

import numpy as np

from luma.utils.color import clamp01, rgb_to_luma, skin_mask


def _smooth(vals: list[float], alpha: float = 0.65) -> list[float]:
    if not vals:
        return []
    out = [vals[0]]
    for v in vals[1:]:
        out.append(alpha * out[-1] + (1 - alpha) * v)
    return out


def derive_shot_params(features: list[dict], strength: float = 0.6) -> list[dict]:
    target_mid = float(np.mean([f["median_luma"] for f in features])) if features else 0.5
    target_contrast = float(np.mean([f["contrast_std"] for f in features])) if features else 0.2
    raw = []
    for feat in features:
        scale = np.clip(target_mid / (feat["median_luma"] + 1e-6), 0.8, 1.25)
        contrast_delta = np.clip((target_contrast - feat["contrast_std"]) * 0.8, -0.1, 0.1)
        shadow_lift = np.clip((0.12 - feat["luma_p5"]) * 0.4, 0.0, 0.08)
        highlight_comp = np.clip((feat["luma_p95"] - 0.88) * 0.5, 0.0, 0.12)
        raw.append(
            {
                "exposure_scale": 1.0 + (scale - 1.0) * strength,
                "contrast_delta": contrast_delta * strength,
                "shadow_lift": shadow_lift * strength,
                "highlight_comp": highlight_comp * strength,
            }
        )

    smoothed = {}
    for key in raw[0].keys() if raw else []:
        smoothed[key] = _smooth([r[key] for r in raw])

    result = []
    for i in range(len(raw)):
        result.append({k: smoothed[k][i] for k in smoothed})
    return result


def apply_adaptation(rgb: np.ndarray, params: dict, safe_skin: bool = True) -> np.ndarray:
    out = rgb.copy()
    out = out * params["exposure_scale"]
    out = (out - 0.5) * (1.0 + params["contrast_delta"]) + 0.5

    hi_th = 0.80
    hi = np.clip((out - hi_th) / (1 - hi_th), 0, 1)
    out = out - hi * params["highlight_comp"]

    sh_th = 0.22
    sh = np.clip((sh_th - out) / sh_th, 0, 1)
    out = out + sh * params["shadow_lift"]

    if safe_skin:
        mask = skin_mask(rgb)[..., None]
        skin_sat_limit = 0.85
        gray = out.mean(axis=-1, keepdims=True)
        sat_reduced = gray + (out - gray) * skin_sat_limit
        out = np.where(mask, sat_reduced, out)

    return clamp01(out)


def shot_index_for_frame(shots: list[dict], idx: int) -> int:
    for i, shot in enumerate(shots):
        if shot["start_frame"] <= idx <= shot["end_frame"]:
            return i
    return max(0, len(shots) - 1)
