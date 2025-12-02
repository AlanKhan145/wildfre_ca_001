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
          data/prepared/patch_index/cluster_{cid:03d}_{split}.csv
    - Nếu file đã tồn tại thì SKIP (giúp resume).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from configs.config import PREP_ROOT, CLUSTER_SPLIT_CSV  # noqa: E402
from src.data.processing import load_event_split, build_patch_index_for_cluster  # noqa: E402
from src.utils.logger import setup_logger  # noqa: E402


def main() -> None:
    # Đảm bảo thư mục logs tồn tại
    log_dir = PREP_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger("prepare_data", log_dir, "prepare_data.log")

    # 1) Đọc EVENT-SPLIT (event_level) từ JSON / CSV qua hàm tiện ích
    df_events = load_event_split()
    if df_events.empty:
        logger.error("load_event_split() trả về DataFrame rỗng – dừng.")
        return

    # 2) Đọc CLUSTER-SPLIT (cluster_level) từ CSV cấu hình
    if not CLUSTER_SPLIT_CSV.exists():
        logger.error("Không tìm thấy file CLUSTER_SPLIT_CSV: %s", CLUSTER_SPLIT_CSV)
        return

    df_clusters = pd.read_csv(CLUSTER_SPLIT_CSV)
    if df_clusters.empty:
        logger.error("CLUSTER_SPLIT_CSV rỗng: %s", CLUSTER_SPLIT_CSV)
        return

    # Chuẩn hóa kiểu dữ liệu
    if "cluster_id" not in df_clusters.columns or "split" not in df_clusters.columns:
        logger.error(
            "CLUSTER_SPLIT_CSV phải có cột 'cluster_id' và 'split' – hiện tại cột: %s",
            df_clusters.columns.tolist(),
        )
        return

    # Loại bỏ trùng (nếu có)
    df_clusters = df_clusters[["cluster_id", "split"]].drop_duplicates()

    out_dir = PREP_ROOT / "patch_index"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 3) Loop theo từng (cluster_id, split) trong bảng cluster-split
    for _, row in df_clusters.iterrows():
        cid = int(row["cluster_id"])
        split = str(row["split"])

        out_path = out_dir / f"cluster_{cid:03d}_{split}.csv"
        if out_path.exists():
            logger.info("Skip cluster %d split %s (đã tồn tại: %s).", cid, split, out_path.as_posix())
            continue

        logger.info("=== Build patch index cho cluster %d, split=%s ===", cid, split)
        df_idx = build_patch_index_for_cluster(df_events, cid, split)

        if df_idx.empty:
            logger.warning("Không tạo được patch index cho cluster %d split %s (DataFrame rỗng).", cid, split)
            continue

        df_idx.to_csv(out_path, index=False)
        logger.info(
            "Đã lưu patch index: %s (n=%d)",
            out_path.as_posix(),
            len(df_idx),
        )


if __name__ == "__main__":
    main()
