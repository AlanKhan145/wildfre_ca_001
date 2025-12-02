#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
scripts/04_run_ft_ca_pipeline_by_cluster.py

Chạy pipeline Ft-Transformer + CA theo CỤM, dựa trên CLUSTER_SPLIT_CSV.

- Đọc danh sách (cluster_id, split) từ CLUSTER_SPLIT_CSV trong configs.config.
- Mặc định chỉ chạy cho các cụm có split == "train".
- Với mỗi cụm:
    1) python scripts/02_train_ft.py --cluster-id CID
    2) python scripts/03_run_ca.py   --cluster-id CID --n-trials 100

Có thể giới hạn:
    - --split train/test/all
    - --start, --end: chỉ chạy cụm trong [start, end]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

# ===== Thêm project root vào sys.path =====
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from configs.config import DEVICE, CLUSTER_SPLIT_CSV  # noqa: E402
from src.utils.logger import setup_logger  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Chạy pipeline Ft-Transformer + CA theo CỤM, dựa trên CLUSTER_SPLIT_CSV."
    )
    p.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "test", "all"],
        help="Chọn split cụm cần chạy (mặc định: train).",
    )
    p.add_argument(
        "--start",
        type=int,
        default=None,
        help="Chỉ chạy các cụm có cluster_id >= start (optional).",
    )
    p.add_argument(
        "--end",
        type=int,
        default=None,
        help="Chỉ chạy các cụm có cluster_id <= end (optional).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Chỉ in lệnh sẽ chạy, không thực thi.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    log_dir = PROJECT_ROOT / "logs" / "pipeline_ft_ca"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("ft_ca_pipeline", log_dir, "ft_ca_pipeline.log")

    logger.info("=== BẮT ĐẦU PIPELINE Ft + CA THEO CỤM ===")
    logger.info("Device: %s", DEVICE)
    logger.info("Cluster split CSV: %s", CLUSTER_SPLIT_CSV)

    cluster_csv_path = Path(CLUSTER_SPLIT_CSV)
    if not cluster_csv_path.exists():
        logger.error("Không tìm thấy CLUSTER_SPLIT_CSV: %s", cluster_csv_path.as_posix())
        sys.exit(1)

    df_clusters = pd.read_csv(cluster_csv_path)
    if "cluster_id" not in df_clusters.columns or "split" not in df_clusters.columns:
        logger.error("CLUSTER_SPLIT_CSV phải có cột 'cluster_id' và 'split'.")
        sys.exit(1)

    # Lọc theo split
    if args.split != "all":
        df_clusters = df_clusters[df_clusters["split"] == args.split]

    # Lọc theo range cluster_id nếu có
    if args.start is not None:
        df_clusters = df_clusters[df_clusters["cluster_id"] >= args.start]
    if args.end is not None:
        df_clusters = df_clusters[df_clusters["cluster_id"] <= args.end]

    if df_clusters.empty:
        logger.warning("Không có cụm nào thỏa điều kiện filter, thoát.")
        sys.exit(0)

    cluster_ids = sorted(df_clusters["cluster_id"].unique())
    logger.info("Các cụm sẽ chạy (%s): %s", args.split, cluster_ids)

    # Đường dẫn script train Ft & run CA
    script_train_ft = PROJECT_ROOT / "scripts" / "02_train_ft.py"
    script_run_ca = PROJECT_ROOT / "scripts" / "03_run_ca.py"

    if not script_train_ft.exists():
        logger.error("Không tìm thấy script 02_train_ft.py: %s", script_train_ft.as_posix())
        sys.exit(1)
    if not script_run_ca.exists():
        logger.error("Không tìm thấy script 03_run_ca.py: %s", script_run_ca.as_posix())
        sys.exit(1)

    for cid in cluster_ids:
        logger.info("----------------------------------------")
        logger.info(
            ">>> BẮT ĐẦU CLUSTER %d (split=%s)",
            cid,
            df_clusters.loc[df_clusters["cluster_id"] == cid, "split"].iloc[0],
        )

        # 1) Train Ft cho cụm
        cmd_ft = [
            sys.executable,
            str(script_train_ft),
            "--cluster-id",
            str(cid),
        ]
        logger.info("Lệnh train Ft: %s", " ".join(cmd_ft))

        if not args.dry_run:
            try:
                res_ft = subprocess.run(cmd_ft, check=False)
                if res_ft.returncode != 0:
                    logger.error(
                        "[cluster %d] Train Ft thất bại (returncode=%d), bỏ qua bước CA.",
                        cid,
                        res_ft.returncode,
                    )
                    continue
            except Exception as e:
                logger.exception(
                    "[cluster %d] Lỗi ngoại lệ khi train Ft, bỏ qua bước CA: %s",
                    cid,
                    str(e),
                )
                continue

        # 2) Chạy CA cho cụm (n_trials = 100)
        cmd_ca = [
            sys.executable,
            str(script_run_ca),
            "--cluster-id",
            str(cid),
            "--n-trials",
            "100",
        ]
        logger.info("Lệnh chạy CA: %s", " ".join(cmd_ca))

        if not args.dry_run:
            try:
                res_ca = subprocess.run(cmd_ca, check=False)
                if res_ca.returncode != 0:
                    logger.error(
                        "[cluster %d] Chạy CA thất bại (returncode=%d).",
                        cid,
                        res_ca.returncode,
                    )
                else:
                    logger.info("[cluster %d] Hoàn thành Ft + CA.", cid)
            except Exception as e:
                logger.exception(
                    "[cluster %d] Lỗi ngoại lệ khi chạy CA: %s",
                    cid,
                    str(e),
                )

    logger.info("=== HOÀN THÀNH PIPELINE Ft + CA THEO CỤM ===")


if __name__ == "__main__":
    main()
