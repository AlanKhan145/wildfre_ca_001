#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
scripts/check_patch_index_stats.py

Nhiệm vụ:
- Đọc bảng CLUSTER-SPLIT (cluster_id, split) từ CLUSTER_SPLIT_CSV.
- Với mỗi (cluster_id, split):
    + Mở file patch index: data/prepared/patch_index/cluster_{cid:03d}_{split}.csv
      (nếu tồn tại).
    + Kiểm tra cột 'label':
        * label > 0  -> coi là POS (cháy)
        * label <= 0 -> coi là NEG (không cháy)
    + Tính:
        - n_total, n_pos, n_neg
        - pos_ratio = n_pos / n_total
        - neg_ratio = n_neg / n_total

- Ghi log chi tiết từng cụm, từng split.
- Lưu thêm một file CSV tổng hợp:
      data/prepared/patch_index/patch_index_stats.csv
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from configs.config import PREP_ROOT, CLUSTER_SPLIT_CSV  # noqa: E402
from src.utils.logger import setup_logger  # noqa: E402


def analyze_one_patch_index(
    csv_path: Path,
    cluster_id: int,
    split: str,
    logger,
) -> Dict[str, Any]:
    """
    Đọc 1 file patch_index và trả về thống kê pos/neg.
    """
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        logger.error(
            "[cluster %d][%s] Lỗi đọc file %s: %s",
            cluster_id,
            split,
            csv_path.as_posix(),
            e,
        )
        return {
            "cluster_id": cluster_id,
            "split": split,
            "n_total": 0,
            "n_pos": 0,
            "n_neg": 0,
            "pos_ratio": np.nan,
            "neg_ratio": np.nan,
        }

    if df.empty:
        logger.warning(
            "[cluster %d][%s] File patch_index rỗng: %s",
            cluster_id,
            split,
            csv_path.as_posix(),
        )
        return {
            "cluster_id": cluster_id,
            "split": split,
            "n_total": 0,
            "n_pos": 0,
            "n_neg": 0,
            "pos_ratio": np.nan,
            "neg_ratio": np.nan,
        }

    if "label" not in df.columns:
        logger.warning(
            "[cluster %d][%s] Không có cột 'label' trong %s – bỏ qua.",
            cluster_id,
            split,
            csv_path.as_posix(),
        )
        return {
            "cluster_id": cluster_id,
            "split": split,
            "n_total": len(df),
            "n_pos": np.nan,
            "n_neg": np.nan,
            "pos_ratio": np.nan,
            "neg_ratio": np.nan,
        }

    labels = df["label"].values.astype(float)
    labels = np.nan_to_num(labels, nan=0.0)

    # Chuẩn hoá: >0 là pos, còn lại là neg
    pos_mask = labels > 0.0
    n_total = labels.shape[0]
    n_pos = int(pos_mask.sum())
    n_neg = int(n_total - n_pos)

    pos_ratio = float(n_pos) / n_total if n_total > 0 else np.nan
    neg_ratio = float(n_neg) / n_total if n_total > 0 else np.nan

    logger.info(
        "[cluster %d][%s] n_total=%d | n_pos=%d (%.4f) | n_neg=%d (%.4f)",
        cluster_id,
        split,
        n_total,
        n_pos,
        pos_ratio,
        n_neg,
        neg_ratio,
    )

    return {
        "cluster_id": cluster_id,
        "split": split,
        "n_total": n_total,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "pos_ratio": pos_ratio,
        "neg_ratio": neg_ratio,
    }


def main() -> None:
    # Thư mục logs riêng cho bước check
    log_dir = PREP_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("check_patch_index", log_dir, "check_patch_index.log")

    # Thư mục chứa các file patch_index
    patch_dir = PREP_ROOT / "patch_index"
    patch_dir.mkdir(parents=True, exist_ok=True)

    if not CLUSTER_SPLIT_CSV.exists():
        logger.error("Không tìm thấy CLUSTER_SPLIT_CSV: %s", CLUSTER_SPLIT_CSV)
        return

    df_clusters = pd.read_csv(CLUSTER_SPLIT_CSV)
    if df_clusters.empty:
        logger.error("CLUSTER_SPLIT_CSV rỗng: %s", CLUSTER_SPLIT_CSV)
        return

    if "cluster_id" not in df_clusters.columns or "split" not in df_clusters.columns:
        logger.error(
            "CLUSTER_SPLIT_CSV phải có cột 'cluster_id' và 'split'. Cột hiện tại: %s",
            df_clusters.columns.tolist(),
        )
        return

    # Loại bỏ trùng
    df_clusters = df_clusters[["cluster_id", "split"]].drop_duplicates()

    logger.info("BẮT ĐẦU KIỂM TRA PATCH_INDEX CHO CÁC CỤM...")
    stats_rows: List[Dict[str, Any]] = []

    for _, row in df_clusters.iterrows():
        cid = int(row["cluster_id"])
        split = str(row["split"])

        csv_path = patch_dir / f"cluster_{cid:03d}_{split}.csv"
        if not csv_path.exists():
            logger.warning(
                "[cluster %d][%s] Không tìm thấy file patch_index: %s",
                cid,
                split,
                csv_path.as_posix(),
            )
            stats_rows.append(
                {
                    "cluster_id": cid,
                    "split": split,
                    "n_total": 0,
                    "n_pos": 0,
                    "n_neg": 0,
                    "pos_ratio": np.nan,
                    "neg_ratio": np.nan,
                }
            )
            continue

        stat = analyze_one_patch_index(csv_path, cid, split, logger)
        stats_rows.append(stat)

    # Tổng hợp toàn bộ thành DataFrame
    df_stats = pd.DataFrame(stats_rows)

    # Lưu ra CSV tổng hợp
    out_stats_csv = patch_dir / "patch_index_stats.csv"
    df_stats.to_csv(out_stats_csv, index=False)
    logger.info("Đã lưu thống kê pos/neg vào: %s", out_stats_csv.as_posix())

    # In quick summary tổng (nếu muốn)
    try:
        for split in sorted(df_stats["split"].dropna().unique()):
            sub = df_stats[df_stats["split"] == split]
            total = sub["n_total"].sum()
            pos = sub["n_pos"].sum()
            neg = sub["n_neg"].sum()
            pos_ratio = float(pos) / total if total > 0 else np.nan
            logger.info(
                "[TỔNG %s] n_total=%d | n_pos=%d (%.4f) | n_neg=%d (%.4f)",
                split,
                total,
                pos,
                pos_ratio,
                neg,
                1.0 - pos_ratio if total > 0 else np.nan,
            )
    except Exception:
        # Nếu có NaN thì thôi, không sao
        pass

    logger.info("=== HOÀN THÀNH KIỂM TRA PATCH_INDEX ===")


if __name__ == "__main__":
    main()
