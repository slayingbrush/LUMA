from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from luma.utils.color import rgb_to_luma


@dataclass
class Shot:
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float


def luma_hist(frame: np.ndarray, bins: int = 64) -> np.ndarray:
    y = rgb_to_luma(frame)
    hist, _ = np.histogram(y, bins=bins, range=(0.0, 1.0), density=True)
    return hist.astype(np.float32)


def detect_shots(frames: list[np.ndarray], fps: float, threshold: float = 0.30) -> list[Shot]:
    if not frames:
        return []
    diffs = [0.0]
    prev = luma_hist(frames[0])
    for frame in frames[1:]:
        cur = luma_hist(frame)
        diffs.append(float(np.mean(np.abs(cur - prev))))
        prev = cur

    cut_idxs = [i for i, d in enumerate(diffs) if d > threshold]
    boundaries = [0] + cut_idxs + [len(frames)]

    shots: list[Shot] = []
    for i in range(len(boundaries) - 1):
        s = boundaries[i]
        e = boundaries[i + 1] - 1
        if e < s:
            continue
        shots.append(
            Shot(
                start_frame=s,
                end_frame=e,
                start_time=s / fps,
                end_time=(e + 1) / fps,
            )
        )
    return shots
