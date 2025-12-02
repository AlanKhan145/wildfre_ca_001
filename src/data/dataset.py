#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import Dataset

from configs.config import PATCH_SIZE, N_BANDS  # thêm N_BANDS
from src.data.transforms import normalize_raster_01, random_augment


class WildfirePatchDataset(Dataset):
    """
    Dataset patch-level cho Ft-Transformer.

    - patch_index: DataFrame từ build_patch_index_for_cluster.
    - mỗi __getitem__ trả về:
        x: Tensor (C, K, K)
        y: Tensor scalar (0/1)
    """

    def __init__(
        self,
        patch_index: pd.DataFrame,
        augment: bool = False,
        cache_snapshots: bool = True,
    ) -> None:
        self.patch_index = patch_index.reset_index(drop=True)
        self.augment = augment
        self.cache_snapshots = cache_snapshots
        self._snapshot_cache: Dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.patch_index)

    # --------------------------- private ---------------------------
    def _load_snapshot(self, tif_path: str) -> np.ndarray:
        """
        Đọc .tif -> (C, H, W) float32, đã normalize + làm sạch NaN/Inf.
        Có cache trong RAM để tránh đọc nhiều lần.
        """
        if self.cache_snapshots and tif_path in self._snapshot_cache:
            return self._snapshot_cache[tif_path]

        path = Path(tif_path)
        with rasterio.open(path) as ds:
            arr = ds.read().astype(np.float32)  # (C, H, W)

        # Chuẩn hóa [0,1] theo cách của bạn
        arr = normalize_raster_01(arr)

        # Làm sạch NaN / Inf
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

        # Đảm bảo số kênh khớp N_BANDS
        c, h, w = arr.shape
        if c > N_BANDS:
            # Cắt bớt kênh thừa (ví dụ dùng 22 band đầu tiên)
            arr = arr[:N_BANDS, :, :]
        elif c < N_BANDS:
            # Pad thêm kênh 0 nếu thiếu
            pad_c = N_BANDS - c
            pad = np.zeros((pad_c, h, w), dtype=np.float32)
            arr = np.concatenate([arr, pad], axis=0)

        if self.cache_snapshots:
            self._snapshot_cache[tif_path] = arr

        return arr

    @staticmethod
    def _crop_patch(
        arr: np.ndarray,
        r: int,
        c: int,
        k: int,
    ) -> np.ndarray:
        """
        Crop patch (C, K, K) quanh tâm (r, c).
        Nếu lòi ra ngoài biên -> pad 0.
        """
        c_, h, w = arr.shape
        half = k // 2

        r0 = r - half
        r1 = r + (k - half)
        c0 = c - half
        c1 = c + (k - half)

        # giới hạn để không vượt biên
        r0_clip, r1_clip = max(0, r0), min(h, r1)
        c0_clip, c1_clip = max(0, c0), min(w, c1)

        patch = arr[:, r0_clip:r1_clip, c0_clip:c1_clip]

        # Pad về đúng (C, K, K)
        pad_top = r0_clip - r0
        pad_bottom = r1 - r1_clip
        pad_left = c0_clip - c0
        pad_right = c1 - c1_clip

        pad_width = (
            (0, 0),
            (pad_top, pad_bottom),
            (pad_left, pad_right),
        )

        patch = np.pad(patch, pad_width, mode="constant", constant_values=0.0)
        return patch.astype(np.float32)

    # --------------------------- public ---------------------------
    def __getitem__(self, idx: int):
        row = self.patch_index.iloc[idx]
        tif_path = row["tif_path"]
        r = int(row["row"])
        c = int(row["col"])

        # ---- xử lý nhãn (label) an toàn ----
        y_raw = row.get("label", 0.0)
        try:
            y = float(y_raw)
        except Exception:
            y = 0.0

        # Nếu label là NaN -> cho về 0
        if np.isnan(y):
            y = 0.0

        # Nếu label kiểu 0/255 hoặc >0 là cháy, chuẩn hóa về {0,1}
        y = 1.0 if y > 0 else 0.0

        # ---- load snapshot & crop patch ----
        snap = self._load_snapshot(tif_path)
        patch = self._crop_patch(snap, r, c, PATCH_SIZE)

        # Augment (nếu có)
        if self.augment:
            patch = random_augment(patch)

        # Đảm bảo đúng dtype + sạch NaN/Inf lần nữa (phòng xa)
        patch = patch.astype(np.float32)
        patch = np.nan_to_num(patch, nan=0.0, posinf=0.0, neginf=0.0)

        x = torch.from_numpy(patch).contiguous()  # (C, K, K)
        y_t = torch.tensor(y, dtype=torch.float32)

        return x, y_t
