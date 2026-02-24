from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class CubeLUT:
    size: int
    table: np.ndarray


def load_cube(path: str | Path) -> CubeLUT:
    size = None
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("LUT_3D_SIZE"):
            size = int(line.split()[-1])
            continue
        if any(line.startswith(prefix) for prefix in ["TITLE", "DOMAIN_MIN", "DOMAIN_MAX"]):
            continue
        parts = line.split()
        if len(parts) == 3:
            rows.append([float(x) for x in parts])
    if size is None:
        raise ValueError("LUT_3D_SIZE missing")
    expected = size**3
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} LUT entries, got {len(rows)}")
    arr = np.array(rows, dtype=np.float32).reshape(size, size, size, 3)
    return CubeLUT(size=size, table=arr)


def apply_lut_trilinear(rgb: np.ndarray, lut: CubeLUT) -> np.ndarray:
    n = lut.size - 1
    xyz = np.clip(rgb, 0.0, 1.0) * n
    i0 = np.floor(xyz).astype(np.int32)
    i1 = np.clip(i0 + 1, 0, n)
    d = xyz - i0

    x0, y0, z0 = i0[..., 0], i0[..., 1], i0[..., 2]
    x1, y1, z1 = i1[..., 0], i1[..., 1], i1[..., 2]

    c000 = lut.table[x0, y0, z0]
    c001 = lut.table[x0, y0, z1]
    c010 = lut.table[x0, y1, z0]
    c011 = lut.table[x0, y1, z1]
    c100 = lut.table[x1, y0, z0]
    c101 = lut.table[x1, y0, z1]
    c110 = lut.table[x1, y1, z0]
    c111 = lut.table[x1, y1, z1]

    dx, dy, dz = d[..., 0:1], d[..., 1:2], d[..., 2:3]
    c00 = c000 * (1 - dz) + c001 * dz
    c01 = c010 * (1 - dz) + c011 * dz
    c10 = c100 * (1 - dz) + c101 * dz
    c11 = c110 * (1 - dz) + c111 * dz
    c0 = c00 * (1 - dy) + c01 * dy
    c1 = c10 * (1 - dy) + c11 * dy
    return c0 * (1 - dx) + c1 * dx
