from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from luma.utils.ffmpeg import probe_video


@dataclass
class VideoMeta:
    width: int
    height: int
    fps: float
    nb_frames: int | None


class VideoReader:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video: {path}")
        probe = probe_video(self.path)
        self.meta = VideoMeta(**probe)

    def __iter__(self):
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            yield rgb

    def close(self) -> None:
        self.cap.release()


class VideoWriter:
    def __init__(self, path: str | Path, width: int, height: int, fps: float):
        self.path = str(path)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(self.path, fourcc, fps, (width, height))
        if not self.writer.isOpened():
            raise RuntimeError(f"Could not open writer: {path}")

    def write_rgb(self, rgb: np.ndarray) -> None:
        bgr = cv2.cvtColor((np.clip(rgb, 0, 1) * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
        self.writer.write(bgr)

    def close(self) -> None:
        self.writer.release()
