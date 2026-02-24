from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from luma.pipeline.adapt import apply_adaptation, shot_index_for_frame
from luma.pipeline.ingest import VideoReader, VideoWriter
from luma.pipeline.look import Look, apply_look
from luma.pipeline.lut import CubeLUT, apply_lut_trilinear
from luma.utils.ffmpeg import mux_audio


def _pipe_frame(
    frame: np.ndarray,
    mode: str,
    shot_params: list[dict],
    shot_defs: list[dict],
    frame_idx: int,
    look: Look | None,
    lut: CubeLUT | None,
    strength: float,
    safe_skin: bool,
) -> np.ndarray:
    out = frame
    if mode == "scene-aware" and shot_params:
        sidx = shot_index_for_frame(shot_defs, frame_idx)
        out = apply_adaptation(out, shot_params[sidx], safe_skin=safe_skin)
    if look:
        out = apply_look(out, look)
    if lut:
        out = apply_lut_trilinear(out, lut)
    return np.clip(out, 0, 1)


def render_video(
    input_video: str,
    output_video: str,
    mode: str,
    shot_defs: list[dict],
    shot_params: list[dict],
    look: Look | None = None,
    lut: CubeLUT | None = None,
    strength: float = 0.6,
    safe_skin: bool = True,
) -> None:
    reader = VideoReader(input_video)
    tmp = Path(tempfile.mkstemp(suffix=".mp4")[1])
    writer = VideoWriter(tmp, reader.meta.width, reader.meta.height, reader.meta.fps)

    for idx, frame in enumerate(tqdm(reader, desc="render", total=reader.meta.nb_frames)):
        out = _pipe_frame(frame, mode, shot_params, shot_defs, idx, look, lut, strength, safe_skin)
        writer.write_rgb(out)

    writer.close()
    reader.close()
    mux_audio(tmp, input_video, output_video)
    tmp.unlink(missing_ok=True)


def render_demo(
    input_video: str,
    output_video: str,
    shot_defs: list[dict],
    shot_params: list[dict],
    lut: CubeLUT | None,
    look: Look | None,
    safe_skin: bool,
) -> None:
    reader = VideoReader(input_video)
    tmp = Path(tempfile.mkstemp(suffix=".mp4")[1])
    writer = VideoWriter(tmp, reader.meta.width, reader.meta.height, reader.meta.fps)

    for idx, frame in enumerate(tqdm(reader, desc="demo", total=reader.meta.nb_frames)):
        static = _pipe_frame(frame, "static", shot_params, shot_defs, idx, look, lut, 0.6, safe_skin)
        aware = _pipe_frame(frame, "scene-aware", shot_params, shot_defs, idx, look, lut, 0.6, safe_skin)
        side = np.concatenate([static[:, : static.shape[1] // 2], aware[:, aware.shape[1] // 2 :]], axis=1)
        bgr = cv2.cvtColor((np.clip(side, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.putText(bgr, "Static LUT", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(bgr, "LUMA", (bgr.shape[1] // 2 + 20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(
            bgr,
            "Preserves look, reduces manual fixes",
            (20, bgr.shape[0] - 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )
        writer.writer.write(bgr)

    writer.close()
    reader.close()
    mux_audio(tmp, input_video, output_video)
    tmp.unlink(missing_ok=True)
