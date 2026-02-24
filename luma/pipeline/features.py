from __future__ import annotations

import numpy as np

from luma.pipeline.scenes import Shot
from luma.utils.color import rgb_to_luma


def _wb_estimate(rgb: np.ndarray) -> dict[str, float]:
    means = rgb.reshape(-1, 3).mean(axis=0)
    avg = float(np.mean(means)) + 1e-6
    gain = avg / (means + 1e-6)
    return {"r_gain": float(gain[0]), "g_gain": float(gain[1]), "b_gain": float(gain[2])}


def compute_shot_features(frames: list[np.ndarray], shots: list[Shot]) -> list[dict]:
    data: list[dict] = []
    for shot in shots:
        seg = np.stack(frames[shot.start_frame : shot.end_frame + 1], axis=0)
        y = rgb_to_luma(seg)
        p5, p50, p95 = np.percentile(y, [5, 50, 95])
        rgb_flat = seg.reshape(-1, 3)
        chroma = np.linalg.norm(rgb_flat - rgb_flat.mean(axis=1, keepdims=True), axis=1)
        data.append(
            {
                "start_frame": shot.start_frame,
                "end_frame": shot.end_frame,
                "start_time": shot.start_time,
                "end_time": shot.end_time,
                "mean_luma": float(np.mean(y)),
                "median_luma": float(np.median(y)),
                "luma_p5": float(p5),
                "luma_p50": float(p50),
                "luma_p95": float(p95),
                "contrast_std": float(np.std(y)),
                "saturation_proxy": float(np.mean(chroma)),
                "white_balance": _wb_estimate(seg),
            }
        )
    return data
