from __future__ import annotations

import json
import subprocess
from pathlib import Path


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, text=True, capture_output=True)


def probe_video(path: str | Path) -> dict:
    """Return width, height, fps and frame count metadata via ffprobe."""
    src = str(path)
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,nb_frames",
        "-of",
        "json",
        src,
    ]
    out = _run(cmd)
    data = json.loads(out.stdout)
    stream = data["streams"][0]
    num, den = stream["r_frame_rate"].split("/")
    fps = float(num) / float(den)
    nb_frames = int(stream["nb_frames"]) if stream.get("nb_frames") else None
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": fps,
        "nb_frames": nb_frames,
    }


def mux_audio(video_no_audio: str | Path, source_video: str | Path, output_path: str | Path) -> None:
    """Mux processed video stream with audio from source when available."""
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_no_audio),
        "-i",
        str(source_video),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-shortest",
        str(output_path),
    ]
    _run(cmd)


def has_audio(path: str | Path) -> bool:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=index",
        "-of",
        "json",
        str(path),
    ]
    out = _run(cmd)
    data = json.loads(out.stdout)
    return len(data.get("streams", [])) > 0
