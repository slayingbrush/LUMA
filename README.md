# LUMA (Scene-Aware LUT Engine) — MVP

LUMA is a scene-aware “dynamic LUT wrapper” for video. It **does not auto-grade** your footage.
Instead, it keeps your chosen look more consistent across changing scenes by applying conservative,
per-shot pre-adjustments before your Look/LUT.

## What it does
- Detects scene/shot boundaries with histogram-based luma cut detection.
- Computes per-shot features (luma stats, contrast proxy, saturation proxy, white-balance estimate).
- Applies either:
  - **Static mode**: Look/LUT only
  - **Scene-aware mode**: constrained adaptation -> Look -> LUT
- Preserves FPS and resolution and remuxes source audio into output.
- Can output side-by-side demo: static LUT vs LUMA.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Requirements: Python 3.11+, FFmpeg (`ffmpeg` and `ffprobe` binaries in PATH).

## CLI usage
Analyze:
```bash
luma analyze input.mp4 --out shots.json
```

Create a look preset JSON:
```bash
luma look-create --preset cinematic --out look.json
```

Apply static LUT:
```bash
luma apply input.mp4 --lut look.cube --mode static --out out_static.mp4
```

Apply scene-aware LUT:
```bash
luma apply input.mp4 --lut look.cube --mode scene-aware --strength 0.6 --out out_luma.mp4
```

Apply scene-aware with a custom Look:
```bash
luma apply input.mp4 --look look.json --mode scene-aware --out out_luma.mp4
```

Apply with both Look and LUT (order: adapt -> look -> LUT):
```bash
luma apply input.mp4 --look look.json --lut look.cube --mode scene-aware --out out_luma.mp4
```

Create side-by-side demo:
```bash
luma demo input.mp4 --lut look.cube --out demo.mp4
```

## Notes / MVP limitations
- Assumes Rec.709/sRGB-like SDR input.
- No HDR management.
- No advanced local tone mapping.
- Skin safety uses a conservative YCbCr skin mask heuristic.
- Parameters are per-shot constants (smoothed across shots) to avoid flicker.
