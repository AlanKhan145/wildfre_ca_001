#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
src/data/processing.py

Chức năng:

- Đọc event-split từ CSV EVENT_CLUSTER_SPLIT_CSV:
    + Cột tối thiểu: event_key, cluster_id, split
    + Parse event_key thành (year, fire_id) hỗ trợ cả dạng:
        * "2018/fire_21688916"
        * "2018/fire_XXXXXXX"
        * "2018_0001", "2018-0001" (fallback)

- Sinh patch index cho từng cluster & split:
    + Mỗi dòng = 1 tâm patch hợp lệ (không vượt biên).
    + label 0/1 theo band "Active fire" tại tâm:
          fire_bin = 1 nếu (value > 0 và finite), ngược lại 0.
    + MỚI: BỎ QUA snapshot .tif nếu KHÔNG có pixel cháy nào
           → tránh tình trạng patch_index toàn ảnh negative.

- Hỗ trợ 2 kiểu dữ liệu trong event-split CSV:
    1) Có cột 'tif_relpath'  → RAW_ROOT / tif_relpath
    2) Không có 'tif_relpath' → tự tìm .tif theo:
           RAW_ROOT / year / fire_<fire_id> / *.tif
       hoặc  RAW_ROOT / year / fire_id / *.tif  (fallback)
"""

from __future__ import annotations

import os
import re
from glob import glob
from pathlib import Path
from typing import Tuple, List

import numpy as np
import pandas as pd
import rasterio

from configs.config import (
    RAW_ROOT,
    PREP_ROOT,
    EVENT_CLUSTER_SPLIT_CSV,
    PATCH_SIZE,
    BAND_FIRE,            # 0-based index (22) như Data Understanding
    NEG_PER_POS_PATCH,
    MAX_PATCH_PER_CLUSTER,
)
from src.utils.logger import setup_logger

# Trong rasterio.read(), band index là 1-based → Active fire = BAND_FIRE + 1
BAND_FIRE_1B: int = BAND_FIRE + 1


# ============================================================
#  ĐỌC EVENT SPLIT + PARSE event_key
# ============================================================

def _parse_event_key(s: str) -> Tuple[object, object]:
    """
    Parse event_key thành (year, fire_id).

    Hỗ trợ:
      - "2018/fire_21688916"
      - "2018/fire_XXXXXXX"
      - "2018_0001" hoặc "2018-0001" (fallback)
    """
    if not isinstance(s, str):
        return (pd.NA, pd.NA)

    s = s.strip()

    # 1) Dạng "2018/fire_21688916"
    m = re.match(r"^(?P<year>\d{4})/fire_(?P<fire_id>\d+)$", s)
    if m:
        return m.group("year"), m.group("fire_id")

    # 2) Dạng "2018/fire_XXXX" (fire_id không thuần số) → lấy phần sau "fire_"
    m = re.match(r"^(?P<year>\d{4})/fire_(?P<fire_id>.+)$", s)
    if m:
        return m.group("year"), m.group("fire_id")

    # 3) Fallback: "2018_0001" hay "2018-0001"
    m = re.match(r"^(?P<year>\d{4})[_-](?P<fire_id>.+)$", s)
    if m:
        return m.group("year"), m.group("fire_id")

    # 4) Không match gì → trả NA
    return (pd.NA, pd.NA)


def load_event_split() -> pd.DataFrame:
    """
    Đọc EVENT_CLUSTER_SPLIT_CSV (event-level) rồi trả về DataFrame có ít nhất:
        - event_key
        - split     ("train" / "test" / (val nếu có))
        - cluster_id (int)
        - year, fire_id (tạo nếu thiếu)
        - (tùy) tif_relpath

    YÊU CẦU:
    - EVENT_CLUSTER_SPLIT_CSV trỏ tới file kiểu:
          event_key,cluster_id,split
          2018/fire_21890013,1,test
          ...
    """
    logger = setup_logger("event_split", PREP_ROOT / "logs", "event_split.log")

    if not EVENT_CLUSTER_SPLIT_CSV.exists():
        logger.error("EVENT_CLUSTER_SPLIT_CSV không tồn tại: %s", EVENT_CLUSTER_SPLIT_CSV)
        return pd.DataFrame()

    df = pd.read_csv(EVENT_CLUSTER_SPLIT_CSV)

    required_cols = {"event_key", "cluster_id", "split"}
    missing = required_cols - set(df.columns)
    if missing:
        logger.error(
            "EVENT_CLUSTER_SPLIT_CSV thiếu các cột bắt buộc: %s (các cột hiện có: %s)",
            ", ".join(sorted(missing)),
            df.columns.tolist(),
        )
        return pd.DataFrame()

    # Nếu chưa có year/fire_id thì parse từ event_key
    if ("year" not in df.columns) or ("fire_id" not in df.columns):
        parsed = df["event_key"].astype(str).apply(_parse_event_key)
        parsed_df = pd.DataFrame(parsed.tolist(), columns=["year", "fire_id"])
        df = pd.concat([df, parsed_df], axis=1)

    # Ép cluster_id về int (nếu có NaN sẽ để nguyên, xử lý sau)
    try:
        df["cluster_id"] = df["cluster_id"].astype(int)
    except Exception:
        logger.warning(
            "Không ép được cluster_id về int hoàn toàn, giữ nguyên kiểu dữ liệu ban đầu."
        )

    return df


# ============================================================
#  SINH TÂM PATCH
# ============================================================

def _iter_patch_centers(
    height: int,
    width: int,
    k: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Trả về tất cả tâm patch hợp lệ (không vượt biên).
    """
    r0 = k // 2
    r1 = height - (k - k // 2)
    c0 = k // 2
    c1 = width - (k - k // 2)

    if r1 <= r0 or c1 <= c0:
        return np.array([], dtype=int), np.array([], dtype=int)

    rows = np.arange(r0, r1, dtype=int)
    cols = np.arange(c0, c1, dtype=int)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    return rr.ravel(), cc.ravel()


# ============================================================
#  HỖ TRỢ BUILD PATCH INDEX
# ============================================================

def _normalize_year_fire(raw_year, raw_fire_id, event_key: str, logger) -> Tuple[str | None, str | None]:
    """
    Chuẩn hóa year & fire_id thành string (hoặc None nếu hỏng):
        - NaN → None
        - float/int → ép về int rồi str
        - string   → str()
    """
    # year
    if raw_year is None or pd.isna(raw_year):
        year = None
    elif isinstance(raw_year, (int, float)):
        year = str(int(raw_year))
    else:
        year = str(raw_year)

    # fire_id
    if raw_fire_id is None or pd.isna(raw_fire_id):
        fire_id = None
    elif isinstance(raw_fire_id, (int, float)):
        fire_id = str(int(raw_fire_id))
    else:
        fire_id = str(raw_fire_id)

    if year is None or fire_id is None:
        logger.warning(
            "Row event_key=%s thiếu year/fire_id sau chuẩn hóa, bỏ qua.",
            event_key,
        )
        return None, None

    return year, fire_id


def _find_tif_paths_for_event(
    row: pd.Series,
    has_tif_relpath: bool,
    logger,
) -> List[Path]:
    """
    Xác định danh sách file .tif cho 1 event.

    Trường hợp 1: df_split có 'tif_relpath'
        -> RAW_ROOT / tif_relpath

    Trường hợp 2: không có 'tif_relpath'
        -> dùng year & fire_id
        -> thử lần lượt:
            1) RAW_ROOT / year / f"fire_{fire_id}" / *.tif
            2) RAW_ROOT / year / fire_id / *.tif  (fallback)
    """
    event_key = row.get("event_key")

    # Có sẵn tif_relpath
    if has_tif_relpath:
        tif_rel = row["tif_relpath"]
        if pd.isna(tif_rel):
            logger.warning("event_key=%s có tif_relpath NaN, bỏ qua.", event_key)
            return []
        return [RAW_ROOT / str(tif_rel)]

    # Không có tif_relpath -> dùng year/fire_id
    raw_year = row.get("year")
    raw_fire = row.get("fire_id")

    year, fire_id = _normalize_year_fire(raw_year, raw_fire, event_key, logger)
    if year is None or fire_id is None:
        return []

    # Dataset thực tế:
    #   RAW_ROOT / year / fire_<fire_id> / *.tif
    #   ví dụ: data/WildfireSpreadTS/2018/fire_21458798/*.tif
    candidates = [
        RAW_ROOT / year / f"fire_{fire_id}",  # khớp structure chính
        RAW_ROOT / year / fire_id,            # fallback nếu thư mục không có prefix fire_
    ]

    tif_paths: List[Path] = []

    for search_dir in candidates:
        if not search_dir.exists():
            continue

        files = sorted(
            Path(p) for p in glob(os.path.join(search_dir.as_posix(), "*.tif"))
        )
        if files:
            tif_paths = files
            break  # dùng directory đầu tiên có file

    if not tif_paths:
        logger.warning(
            "Thư mục không tồn tại hoặc không có .tif cho event_key=%s, thử dirs: %s",
            event_key,
            ", ".join(d.as_posix() for d in candidates),
        )

    return tif_paths


# ============================================================
#  BUILD PATCH INDEX CHÍNH
# ============================================================

def build_patch_index_for_cluster(
    df_split: pd.DataFrame,
    cluster_id: int,
    split: str,
) -> pd.DataFrame:
    """
    Quét tất cả snapshot thuộc (cluster_id, split) và sinh patch-index.

    Input:
        df_split : DataFrame từ load_event_split()
                   (ít nhất: event_key, cluster_id, split, year, fire_id, ...)

    Output DataFrame:
        - event_key
        - year
        - fire_id
        - cluster_id
        - split
        - tif_path (absolute path)
        - row, col (tâm patch)
        - label (0/1 theo band Active fire tại tâm)

    MỚI:
        - BỎ QUA mọi snapshot .tif mà BAND_FIRE không có pixel > 0
          → tránh trường hợp cluster toàn patch negative.
    """
    logger = setup_logger("patch_index", PREP_ROOT / "logs", "patch_index.log")

    df_sub = df_split[
        (df_split["cluster_id"] == cluster_id)
        & (df_split["split"] == split)
    ]

    if df_sub.empty:
        logger.warning("Không có event nào cho cluster %d split %s", cluster_id, split)
        return pd.DataFrame()

    has_tif_relpath = "tif_relpath" in df_split.columns
    rows_all: list[pd.DataFrame] = []

    for _, row in df_sub.iterrows():
        event_key = row.get("event_key")
        year = row.get("year")
        fire_id = row.get("fire_id")

        # 1) Tìm danh sách .tif cho event này
        tif_paths = _find_tif_paths_for_event(row, has_tif_relpath, logger)
        if not tif_paths:
            logger.warning(
                "Không tìm thấy file .tif cho event_key=%s (cluster=%d, split=%s)",
                event_key,
                cluster_id,
                split,
            )
            continue

        # 2) Chuẩn hóa year/fire_id để ghi vào patch_index
        year_str, fire_str = _normalize_year_fire(year, fire_id, event_key, logger)
        if year_str is None or fire_str is None:
            # _normalize_year_fire đã log warning, ở đây skip
            continue

        # 3) Với mỗi snapshot .tif -> tạo patch index
        for tif_path in tif_paths:
            tif_path = Path(tif_path)
            if not tif_path.exists():
                logger.warning("Missing tif: %s", tif_path)
                continue

            with rasterio.open(tif_path) as ds:
                h, w = ds.height, ds.width

                # Đảm bảo có band Active fire
                if ds.count < BAND_FIRE_1B:
                    logger.warning(
                        "[cluster %d | %s] %s thiếu band fire=%d → SKIP snapshot.",
                        cluster_id,
                        split,
                        tif_path.as_posix(),
                        BAND_FIRE,
                    )
                    continue

                # Đọc band Active fire (1-based index)
                fire_raw = ds.read(BAND_FIRE_1B).astype(np.float32)

            # Nhị phân hóa giống Data Understanding:
            #   fire_bin = 1 nếu (finite & > 0), else 0
            fire_bin = np.where(
                np.isfinite(fire_raw) & (fire_raw > 0),
                1,
                0,
            ).astype(np.uint8)

            # --- Nếu snapshot không có pixel cháy nào thì bỏ luôn ---
            if fire_bin.sum() == 0:
                logger.info(
                    "[cluster %d | %s] Snapshot %s không có pixel cháy (band=%d) → SKIP.",
                    cluster_id,
                    split,
                    tif_path.as_posix(),
                    BAND_FIRE,
                )
                continue

            rr, cc = _iter_patch_centers(h, w, PATCH_SIZE)
            if rr.size == 0:
                continue

            # Label theo giá trị binary tại tâm
            labels = fire_bin[rr, cc].astype(np.int64)

            df_idx = pd.DataFrame(
                {
                    "event_key": event_key,
                    "year": year_str,
                    "fire_id": fire_str,
                    "cluster_id": cluster_id,
                    "split": split,
                    "tif_path": tif_path.as_posix(),
                    "row": rr,
                    "col": cc,
                    "label": labels,
                }
            )
            rows_all.append(df_idx)

    if not rows_all:
        logger.warning(
            "Không tạo được patch index (hoặc tất cả snapshot không có cháy) cho cluster %d split %s",
            cluster_id,
            split,
        )
        return pd.DataFrame()

    df_idx = pd.concat(rows_all, ignore_index=True)

    # Thống kê trước sampling
    n_pos_total = int((df_idx["label"] == 1).sum())
    n_neg_total = int((df_idx["label"] == 0).sum())
    logger.info(
        "[cluster %d | %s] Tổng patch trước sampling: pos=%d, neg=%d",
        cluster_id,
        split,
        n_pos_total,
        n_neg_total,
    )

    if n_pos_total == 0:
        logger.warning(
            "[cluster %d | %s] Sau khi bỏ snapshot all-neg vẫn không có patch dương nào → trả về DataFrame rỗng.",
            cluster_id,
            split,
        )
        return pd.DataFrame()

    # ================== OPTIONAL: xử lý imbalance ==================
    # Chỉ áp dụng trên split='train' để giữ phân bố thật của test
    if (split == "train") and (NEG_PER_POS_PATCH is not None):
        pos_mask = df_idx["label"] == 1
        neg_mask = ~pos_mask
        n_pos = pos_mask.sum()
        n_neg = neg_mask.sum()

        if n_pos > 0 and n_neg > 0:
            n_neg_keep = int(n_pos * NEG_PER_POS_PATCH)
            n_neg_keep = min(n_neg_keep, n_neg)

            logger.info(
                "[cluster %d | %s] Sampling neg theo tỉ lệ NEG_PER_POS_PATCH=%.2f: giữ %d / %d neg",
                cluster_id,
                split,
                NEG_PER_POS_PATCH,
                n_neg_keep,
                n_neg,
            )

            neg_idx = df_idx[neg_mask].sample(
                n=n_neg_keep,
                random_state=42,
            )
            df_idx = pd.concat([df_idx[pos_mask], neg_idx], ignore_index=True)

    # Giới hạn tổng patch / cluster (nếu cần)
    if (MAX_PATCH_PER_CLUSTER is not None) and (len(df_idx) > MAX_PATCH_PER_CLUSTER):
        logger.info(
            "[cluster %d | %s] Giới hạn MAX_PATCH_PER_CLUSTER=%d: từ %d → %d",
            cluster_id,
            split,
            MAX_PATCH_PER_CLUSTER,
            len(df_idx),
            MAX_PATCH_PER_CLUSTER,
        )
        df_idx = df_idx.sample(n=MAX_PATCH_PER_CLUSTER, random_state=42)

    # Shuffle
    df_idx = df_idx.sample(frac=1.0, random_state=42).reset_index(drop=True)

    # Log lại tỉ lệ cuối cùng
    n_pos_final = int((df_idx["label"] == 1).sum())
    n_neg_final = int((df_idx["label"] == 0).sum())
    logger.info(
        "[cluster %d | %s] Patch index FINAL: n=%d (pos=%d, neg=%d)",
        cluster_id,
        split,
        len(df_idx),
        n_pos_final,
        n_neg_final,
    )

    return df_idx
