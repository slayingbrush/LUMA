from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from luma.pipeline.adapt import derive_shot_params
from luma.pipeline.features import compute_shot_features
from luma.pipeline.ingest import VideoReader
from luma.pipeline.look import load_look, preset_look, save_look
from luma.pipeline.lut import load_cube
from luma.pipeline.render import render_demo, render_video
from luma.pipeline.scenes import detect_shots


def analyze_video(input_video: str, out_json: str, threshold: float = 0.30) -> list[dict]:
    start = time.time()
    reader = VideoReader(input_video)
    frames = list(reader)
    shots = detect_shots(frames, reader.meta.fps, threshold=threshold)
    features = compute_shot_features(frames, shots)
    Path(out_json).write_text(json.dumps(features, indent=2))
    reader.close()
    print(f"Detected {len(features)} shots in {time.time() - start:.2f}s")
    return features


def _load_or_analyze(input_video: str, shots_json: str | None) -> list[dict]:
    if shots_json and Path(shots_json).exists():
        return json.loads(Path(shots_json).read_text())
    tmp = Path("shots.json")
    return analyze_video(input_video, str(tmp))


def main() -> None:
    parser = argparse.ArgumentParser(prog="luma")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_an = sub.add_parser("analyze")
    p_an.add_argument("input_video")
    p_an.add_argument("--out", required=True)
    p_an.add_argument("--threshold", type=float, default=0.30)

    p_apply = sub.add_parser("apply")
    p_apply.add_argument("input_video")
    p_apply.add_argument("--lut")
    p_apply.add_argument("--look")
    p_apply.add_argument("--mode", choices=["static", "scene-aware"], default="scene-aware")
    p_apply.add_argument("--shots-json")
    p_apply.add_argument("--strength", type=float, default=0.6)
    p_apply.add_argument("--safe-skin", dest="safe_skin", action="store_true", default=True)
    p_apply.add_argument("--no-safe-skin", dest="safe_skin", action="store_false")
    p_apply.add_argument("--out", required=True)

    p_look = sub.add_parser("look-create")
    p_look.add_argument("--preset", default="neutral")
    p_look.add_argument("--out", required=True)

    p_demo = sub.add_parser("demo")
    p_demo.add_argument("input_video")
    p_demo.add_argument("--lut")
    p_demo.add_argument("--look")
    p_demo.add_argument("--shots-json")
    p_demo.add_argument("--out", required=True)

    args = parser.parse_args()

    if args.cmd == "analyze":
        analyze_video(args.input_video, args.out, threshold=args.threshold)
        return

    if args.cmd == "look-create":
        save_look(preset_look(args.preset), args.out)
        print(f"Saved look preset '{args.preset}' to {args.out}")
        return

    if args.cmd in {"apply", "demo"}:
        if not args.lut and not args.look:
            raise SystemExit("Provide at least one of --lut or --look")
        shots = _load_or_analyze(args.input_video, args.shots_json)
        shot_params = derive_shot_params(shots, strength=getattr(args, "strength", 0.6))
        lut = load_cube(args.lut) if args.lut else None
        look = load_look(args.look) if args.look else None

        print(f"shots={len(shots)} mode={getattr(args, 'mode', 'scene-aware')} safe_skin={getattr(args, 'safe_skin', True)}")
        for idx, p in enumerate(shot_params):
            print(f"shot[{idx}] params={p}")

        if args.cmd == "apply":
            render_video(
                args.input_video,
                args.out,
                mode=args.mode,
                shot_defs=shots,
                shot_params=shot_params,
                look=look,
                lut=lut,
                strength=args.strength,
                safe_skin=args.safe_skin,
            )
            print(f"Wrote {args.out}")
        else:
            render_demo(
                args.input_video,
                args.out,
                shot_defs=shots,
                shot_params=shot_params,
                lut=lut,
                look=look,
                safe_skin=True,
            )
            print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
