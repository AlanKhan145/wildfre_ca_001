#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import numpy as np


def normalize_raster_01(
    arr: np.ndarray,
    p_low: float = 1.0,
    p_high: float = 99.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Chuẩn hóa robust về [0, 1] theo từng band (C, H, W).

    - Dùng percentile [p_low, p_high] để giảm ảnh hưởng outlier.
    - Nếu band gần như hằng số -> gán 0.
    """
    assert arr.ndim == 3, "Expect (C, H, W)"
    c, h, w = arr.shape
    out = np.empty_like(arr, dtype=np.float32)

    flat = arr.reshape(c, -1)

    for i in range(c):
        band = flat[i]
        band = band[np.isfinite(band)]
        if band.size == 0:
            out[i] = 0.0
            continue

        lo = np.percentile(band, p_low)
        hi = np.percentile(band, p_high)

        if np.abs(hi - lo) < eps:
            out[i] = 0.0
            continue

        band_full = arr[i].astype(np.float32)
        band_full = np.clip(band_full, lo, hi)
        band_full = (band_full - lo) / (hi - lo + eps)
        out[i] = band_full

    return out


def random_augment(patch: np.ndarray) -> np.ndarray:
    """
    Data augmentation đơn giản:
        - Flip ngang / dọc ngẫu nhiên
        - Rotate 0 / 90 / 180 / 270 độ
    Input: (C, H, W) numpy
    """
    import random

    x = patch
    if random.random() < 0.5:
        x = x[:, :, ::-1]  # flip ngang
    if random.random() < 0.5:
        x = x[:, ::-1, :]  # flip dọc

    k = random.randint(0, 3)
    x = np.rot90(x, k=k, axes=(1, 2))

    return x.copy()
