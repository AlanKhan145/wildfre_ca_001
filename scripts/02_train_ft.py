#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.model_selection import train_test_split  # dùng khi không có _test.csv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from configs.config import (  # noqa: E402
    PREP_ROOT,
    MODELS_ROOT,
    BATCH_SIZE,
    NUM_WORKERS,
    PIN_MEMORY,
    FT_MAX_EPOCHS,
    FT_PATIENCE,
    FT_LR,
    FT_WEIGHT_DECAY,
    N_BANDS,
    CLUSTER_SPLIT_CSV,   # <== thêm
    seed_everything,
)
from src.data.dataset import WildfirePatchDataset  # noqa: E402
from src.models.ft_transformer import FtModelConfig, build_ft_model  # noqa: E402
from src.models.losses import BCEDiceLoss  # noqa: E402
from src.engine.trainer import Trainer, TrainerConfig  # noqa: E402
from src.utils.logger import setup_logger  # noqa: E402


# ============================================================
#  ARGPARSE
# ============================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Train Ft-Transformer.\n"
            "- Nếu truyền --cluster-id: train 1 cụm.\n"
            "- Nếu KHÔNG truyền --cluster-id: train TẤT CẢ cụm có split='train'."
        )
    )
    p.add_argument(
        "--cluster-id",
        type=int,
        default=None,
        help="ID cụm cần train. Bỏ trống để train tất cả cụm split='train'.",
    )
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ============================================================
#  HÀM TRAIN CHO 1 CỤM
# ============================================================

def train_one_cluster(cluster_id: int, seed: int) -> None:
    """Train Ft-Transformer cho đúng 1 cluster."""
    seed_everything(seed)

    # Thư mục log + ckpt cho cụm này
    log_dir = MODELS_ROOT / "ft_transformer" / f"cluster_{cluster_id:03d}"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(f"ft_cluster_{cluster_id}", log_dir, "train.log")

    logger.info("=== Train Ft-Transformer cho cluster %d ===", cluster_id)

    # ----------------- load patch index -----------------
    idx_dir = PREP_ROOT / "patch_index"
    train_csv = idx_dir / f"cluster_{cluster_id:03d}_train.csv"
    test_csv = idx_dir / f"cluster_{cluster_id:03d}_test.csv"  # dùng làm val/test

    if not train_csv.exists():
        logger.error(
            "Thiếu patch index TRAIN cho cluster %d: %s",
            cluster_id,
            train_csv.as_posix(),
        )
        raise FileNotFoundError(f"Missing train csv for cluster {cluster_id}")

    df_train_full = pd.read_csv(train_csv)

    # Ưu tiên dùng file _test.csv làm val/test nếu có
    if test_csv.exists():
        logger.info(
            "Dùng TEST làm tập validation cho cluster %d: %s",
            cluster_id,
            test_csv.as_posix(),
        )
        df_val = pd.read_csv(test_csv)
        df_train = df_train_full
    else:
        # Không có _test.csv -> fallback tách từ train
        logger.warning(
            "Không tìm thấy patch index TEST cho cluster %d (%s). "
            "Tự chia 80%% train / 20%% val từ train.csv.",
            cluster_id,
            test_csv.as_posix(),
        )

        if len(df_train_full) < 10:
            logger.warning(
                "Số patch train quá ít (n=%d). Dùng chung train làm val.",
                len(df_train_full),
            )
            df_train = df_train_full
            df_val = df_train_full.copy()
        else:
            df_train, df_val = train_test_split(
                df_train_full,
                test_size=0.2,
                random_state=seed,
                stratify=(
                    df_train_full["label"]
                    if "label" in df_train_full.columns
                    else None
                ),
            )
            logger.info(
                "Tự tách train/val: n_train=%d, n_val=%d",
                len(df_train),
                len(df_val),
            )

    # ----------------- dataset & dataloader -----------------
    ds_train = WildfirePatchDataset(df_train, augment=True)
    ds_val = WildfirePatchDataset(df_val, augment=False)

    train_loader = DataLoader(
        ds_train,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )
    val_loader = DataLoader(
        ds_val,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )

    logger.info(
        "Số patch: train=%d, val(test)=%d | batch_train=%d, batch_val=%d",
        len(ds_train),
        len(ds_val),
        len(train_loader),
        len(val_loader),
    )

    # ----------------- model -----------------
    cfg = FtModelConfig(in_channels=N_BANDS)
    model = build_ft_model(cfg)

    loss_fn = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
    optimizer = AdamW(model.parameters(), lr=FT_LR, weight_decay=FT_WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        cfg=TrainerConfig(max_epochs=FT_MAX_EPOCHS, patience=FT_PATIENCE),
        scheduler=scheduler,
        logger=logger,
    )

    result = trainer.fit(train_loader, val_loader)
    logger.info("Best F1 val(test): %.4f", result.get("best_f1", -1.0))

    # Lưu best checkpoint
    if trainer.best_state is not None:
        ckpt_path = log_dir / "best_ft_transformer.pt"
        torch.save(trainer.best_state, ckpt_path)
        logger.info("Đã lưu checkpoint: %s", ckpt_path.as_posix())
    else:
        logger.warning("Không có best_state để lưu (trainer.best_state is None).")


# ============================================================
#  MAIN: 1 CỤM HOẶC TẤT CẢ CỤM TRAIN
# ============================================================

def main() -> None:
    args = parse_args()

    if args.cluster_id is not None:
        # --- Train 1 cụm được chỉ định ---
        train_one_cluster(args.cluster_id, args.seed)
        return

    # --- Không truyền cluster-id -> train tất cả cụm train ---
    root_logger = setup_logger("ft_all_clusters", MODELS_ROOT, "ft_all_clusters.log")
    root_logger.info("Không truyền --cluster-id → train tất cả cụm có split='train'.")

    # Đọc CLUSTER_SPLIT_CSV để lấy danh sách cụm train
    df_split = pd.read_csv(CLUSTER_SPLIT_CSV)
    train_clusters = (
        df_split[df_split["split"] == "train"]["cluster_id"]
        .dropna()
        .unique()
        .tolist()
    )
    train_clusters = sorted(int(c) for c in train_clusters)

    root_logger.info("Danh sách cụm train: %s", train_clusters)

    for cid in train_clusters:
        root_logger.info("----- BẮT ĐẦU CLUSTER %d -----", cid)
        try:
            # mỗi cụm seed khác nhau 1 chút để đa dạng
            train_one_cluster(cid, seed=args.seed + cid)
            root_logger.info("----- HOÀN THÀNH CLUSTER %d -----", cid)
        except Exception as e:
            root_logger.exception(
                "Lỗi khi train cluster %d, bỏ qua cụm này. Error: %s", cid, e
            )

    root_logger.info("=== ĐÃ TRAIN XONG TẤT CẢ CỤM split='train' ===")


if __name__ == "__main__":
    main()
