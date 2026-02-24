import numpy as np

from luma.pipeline.adapt import derive_shot_params
from luma.pipeline.look import Look, apply_look
from luma.pipeline.lut import CubeLUT, apply_lut_trilinear


def test_trilinear_identity_like_lut():
    size = 2
    table = np.zeros((size, size, size, 3), dtype=np.float32)
    for i in range(size):
        for j in range(size):
            for k in range(size):
                table[i, j, k] = [i, j, k]
    table /= (size - 1)
    lut = CubeLUT(size=size, table=table)
    pix = np.array([[[0.2, 0.7, 0.4]]], dtype=np.float32)
    out = apply_lut_trilinear(pix, lut)
    assert np.allclose(out, pix, atol=1e-4)


def test_derive_params_count_and_bounds():
    feats = [
        {"median_luma": 0.3, "contrast_std": 0.2, "luma_p5": 0.05, "luma_p95": 0.93},
        {"median_luma": 0.6, "contrast_std": 0.1, "luma_p5": 0.15, "luma_p95": 0.84},
    ]
    params = derive_shot_params(feats, strength=0.6)
    assert len(params) == 2
    for p in params:
        assert 0.8 <= p["exposure_scale"] <= 1.25


def test_apply_look_changes_pixels():
    img = np.full((4, 4, 3), 0.5, dtype=np.float32)
    out = apply_look(img, Look(exposure=0.2, contrast=1.1, saturation=1.0, warmth=0.03))
    assert np.isfinite(out).all()
    assert not np.allclose(out, img)
