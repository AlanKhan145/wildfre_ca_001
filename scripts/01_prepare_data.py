#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
scripts/prepare_patch_index.py

Nhiệm vụ:
- Đọc bảng EVENT-SPLIT (event-level) qua load_event_split():
    + chứa: event_key, cluster_id, split, year, fire_id, ...
- Đọc bảng CLUSTER-SPLIT (cluster-level) từ CLUSTER_SPLIT_CSV:
    + chứa: cluster_id, split  (train / test, ...)

Với mỗi (cluster_id, split) trong bảng CLUSTER-SPLIT:
    - Gọi build_patch_index_for_cluster(df_events, cluster_id, split)
    - Lưu CSV patch-index:
          PREP_ROOT/patch_index/cluster_{cid:03d}_{split}.csv
    - Nếu file đã tồn tại thì SKIP (giúp resume).

MỚI:
- Sau khi chạy xong, tổng hợp lại thống kê:
      cluster_id, split, n_total, n_pos, n_neg, pos_ratio, neg_ratio
  và lưu vào:
      PREP_ROOT/patch_index/patch_index_stats.csv
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Dict, Any

import pandas as pd

# Thiết lập PROJECT_ROOT
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from configs.config import PREP_ROOT, CLUSTER_SPLIT_CSV  # noqa: E402
from src.data.processing import (                         # noqa: E402
    load_event_split,
    build_patch_index_for_cluster,
)
from src.utils.logger import setup_logger                 # noqa: E402


def main() -> None:
    # Đảm bảo thư mục logs tồn tại
    log_dir = PREP_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger("prepare_patch_index", log_dir, "prepare_patch_index.log")

    # 1) Đọc EVENT-SPLIT (event_level)
    df_events = load_event_split()
    if df_events.empty:
        logger.error("load_event_split() trả về DataFrame rỗng – dừng.")
        return

    # 2) Đọc CLUSTER-SPLIT (cluster_level)
    if not CLUSTER_SPLIT_CSV.exists():
        logger.error("Không tìm thấy file CLUSTER_SPLIT_CSV: %s", CLUSTER_SPLIT_CSV)
        return

    df_clusters = pd.read_csv(CLUSTER_SPLIT_CSV)
    if df_clusters.empty:
        logger.error("CLUSTER_SPLIT_CSV rỗng: %s", CLUSTER_SPLIT_CSV)
        return

    # Kiểm tra cột bắt buộc
    if "cluster_id" not in df_clusters.columns or "split" not in df_clusters.columns:
        logger.error(
            "CLUSTER_SPLIT_CSV phải có cột 'cluster_id' và 'split' – hiện tại cột: %s",
            df_clusters.columns.tolist(),
        )
        return

    # Lọc các cột cần thiết + loại trùng
    df_clusters = df_clusters[["cluster_id", "split"]].drop_duplicates()

    out_dir = PREP_ROOT / "patch_index"
    out_dir.mkdir(parents=True, exist_ok=True)

    stats_rows: List[Dict[str, Any]] = []

    # 3) Loop theo từng (cluster_id, split) trong bảng cluster-split
    for _, row in df_clusters.iterrows():
        try:
            cid = int(row["cluster_id"])
        except Exception:
            logger.warning("cluster_id không phải số nguyên: %r – skip", row["cluster_id"])
            continue

        split = str(row["split"])

        out_path = out_dir / f"cluster_{cid:03d}_{split}.csv"
        if out_path.exists():
            logger.info(
                "Skip cluster %d split %s (đã tồn tại: %s).",
                cid,
                split,
                out_path.as_posix(),
            )
            # Ghi thêm stats để không mất thông tin
            try:
                df_existing = pd.read_csv(out_path)
                if not df_existing.empty and "label" in df_existing.columns:
                    n_total = len(df_existing)
                    n_pos = int((df_existing["label"] == 1).sum())
                    n_neg = int((df_existing["label"] == 0).sum())
                    stats_rows.append(
                        _make_stats_row(cid, split, n_total, n_pos, n_neg)
                    )
            except Exception as e:
                logger.warning(
                    "Không đọc được file patch-index cũ %s để thống kê: %s",
                    out_path.as_posix(),
                    e,
                )
            continue

        logger.info("=== Build patch index cho cluster %d, split=%s ===", cid, split)
        df_idx = build_patch_index_for_cluster(df_events, cid, split)

        if df_idx.empty:
            logger.warning(
                "Không tạo được patch index cho cluster %d split %s (DataFrame rỗng).",
                cid,
                split,
            )
            continue

        # Lưu patch index
        df_idx.to_csv(out_path, index=False)
        logger.info(
            "Đã lưu patch index: %s (n=%d)",
            out_path.as_posix(),
            len(df_idx),
        )

        # Thống kê pos/neg cho cluster này
        if "label" in df_idx.columns:
            n_total = len(df_idx)
            n_pos = int((df_idx["label"] == 1).sum())
            n_neg = int((df_idx["label"] == 0).sum())
            stats_rows.append(
                _make_stats_row(cid, split, n_total, n_pos, n_neg)
            )

    # 4) Sau khi loop xong, nếu có stats thì tổng hợp lại và lưu
    if stats_rows:
        df_stats = pd.DataFrame(stats_rows)

        # Thêm 2 dòng tổng train/test
        for sp in sorted(df_stats["split"].unique()):
            df_sp = df_stats[df_stats["split"] == sp]
            n_total = int(df_sp["n_total"].sum())
            n_pos = int(df_sp["n_pos"].sum())
            n_neg = int(df_sp["n_neg"].sum())
            stats_rows.append(
                _make_stats_row("ALL", sp, n_total, n_pos, n_neg)
            )

        df_stats_final = pd.DataFrame(stats_rows)

        stats_path = out_dir / "patch_index_stats.csv"
        df_stats_final.to_csv(stats_path, index=False)
        logger.info(
            "Đã lưu thống kê pos/neg vào: %s",
            stats_path.as_posix(),
        )
    else:
        logger.warning("Không có cluster nào sinh được patch index → không có stats.")


def _make_stats_row(
    cluster_id,
    split: str,
    n_total: int,
    n_pos: int,
    n_neg: int,
) -> dict:
    """Tạo 1 record thống kê cho (cluster_id, split)."""
    if n_total <= 0:
        pos_ratio = 0.0
        neg_ratio = 0.0
    else:
        pos_ratio = n_pos / n_total
        neg_ratio = n_neg / n_total

    return {
        "cluster_id": cluster_id,
        "split": split,
        "n_total": int(n_total),
        "n_pos": int(n_pos),
        "n_neg": int(n_neg),
        "pos_ratio": float(pos_ratio),
        "neg_ratio": float(neg_ratio),
    }


if __name__ == "__main__":
    main()
