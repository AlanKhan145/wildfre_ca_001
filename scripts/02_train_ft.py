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
from sklearn.model_selection import train_test_split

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
    CLUSTER_SPLIT_CSV,
    NEG_PER_POS_PATCH,
    MAX_PATCH_PER_CLUSTER,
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
#  HELPER: CÂN BẰNG POS/NEG (KHÔNG GIỚI HẠN SIZE Ở ĐÂY)
# ============================================================

def _balance_pos_neg(
    df: pd.DataFrame,
    seed: int,
    logger,
    split_name: str = "train",
) -> pd.DataFrame:
    """
    - Giữ toàn bộ patch dương (label=1).
    - Undersample patch âm (label=0) theo NEG_PER_POS_PATCH (nếu được set).
    - KHÔNG giới hạn tổng số patch ở đây (giới hạn đã làm trên df_full trước khi 80/20).
    """
    orig_n = len(df)

    if "label" not in df.columns:
        logger.warning(
            "[%s] Không có cột 'label' trong patch_index, bỏ qua cân bằng pos/neg.",
            split_name,
        )
        df_bal = df
    else:
        pos = df[df["label"] == 1]
        neg = df[df["label"] == 0]

        n_pos = len(pos)
        n_neg = len(neg)

        if n_pos == 0:
            logger.warning(
                "[%s] Không có patch dương (label=1). Giữ nguyên toàn bộ %d patch.",
                split_name,
                orig_n,
            )
            df_bal = df
        else:
            if NEG_PER_POS_PATCH is not None:
                max_neg = int(NEG_PER_POS_PATCH * n_pos)
                if n_neg > max_neg:
                    logger.info(
                        "[%s] Undersample neg: n_pos=%d, n_neg=%d -> max_neg=%d (ratio=%.1f)",
                        split_name,
                        n_pos,
                        n_neg,
                        max_neg,
                        NEG_PER_POS_PATCH,
                    )
                    neg = neg.sample(n=max_neg, random_state=seed)
            df_bal = pd.concat([pos, neg], axis=0)

    # Shuffle lại
    df_bal = df_bal.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    logger.info(
        "[%s] Số patch sau cân bằng pos/neg: %d (ban đầu %d)",
        split_name,
        len(df_bal),
        orig_n,
    )
    return df_bal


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
    test_csv  = idx_dir / f"cluster_{cluster_id:03d}_test.csv"

    if (not train_csv.exists()) and (not test_csv.exists()):
        logger.error(
            "KHÔNG tìm thấy patch index TRAIN/TEST cho cluster %d.\n"
            "  train: %s\n  test : %s",
            cluster_id,
            train_csv.as_posix(),
            test_csv.as_posix(),
        )
        raise FileNotFoundError(f"Missing both train/test csv for cluster {cluster_id}")

    dfs = []
    if train_csv.exists():
        df_train_raw = pd.read_csv(train_csv)
        dfs.append(df_train_raw)
        logger.info(
            "Đọc TRAIN patch_index: %s (n=%d)",
            train_csv.as_posix(),
            len(df_train_raw),
        )
    else:
        logger.warning(
            "Không tìm thấy patch index TRAIN cho cluster %d: %s",
            cluster_id,
            train_csv.as_posix(),
        )

    if test_csv.exists():
        df_test_raw = pd.read_csv(test_csv)
        dfs.append(df_test_raw)
        logger.info(
            "Đọc TEST patch_index: %s (n=%d)",
            test_csv.as_posix(),
            len(df_test_raw),
        )
    else:
        logger.warning(
            "Không tìm thấy patch index TEST cho cluster %d: %s",
            cluster_id,
            test_csv.as_posix(),
        )

    df_full = pd.concat(dfs, axis=0, ignore_index=True)
    logger.info(
        "Kết hợp TRAIN + TEST (nếu có) thành FULL: n_full=%d",
        len(df_full),
    )

    # ----------------- GIỚI HẠN SỐ PATCH TRÊN FULL (NẾU CẦN) -----------------
    if MAX_PATCH_PER_CLUSTER is not None and len(df_full) > MAX_PATCH_PER_CLUSTER:
        logger.info(
            "[full] Giới hạn số patch FULL: %d -> %d (MAX_PATCH_PER_CLUSTER)",
            len(df_full),
            MAX_PATCH_PER_CLUSTER,
        )
        df_full = df_full.sample(n=MAX_PATCH_PER_CLUSTER, random_state=seed).reset_index(drop=True)

    # ----------------- CHIA 80/20: train / val -----------------
    if len(df_full) < 10:
        logger.warning(
            "Số patch FULL quá ít (n=%d). Dùng df_full làm cả train và val.",
            len(df_full),
        )
        df_train_split = df_full
        df_val_split   = df_full.copy()
    else:
        df_train_split, df_val_split = train_test_split(
            df_full,
            test_size=0.2,
            random_state=seed,
            stratify=(df_full["label"] if "label" in df_full.columns else None),
        )
        logger.info(
            "Chia 80/20 từ FULL (sau khi limit nếu có): n_train=%d, n_val=%d",
            len(df_train_split),
            len(df_val_split),
        )

    # ---- CÂN BẰNG POS/NEG (KHÔNG GIỚI HẠN SIZE THÊM) ----
    df_train = _balance_pos_neg(df_train_split, seed, logger, split_name="train")
    df_val   = _balance_pos_neg(df_val_split,   seed, logger, split_name="val")

    # ----------------- dataset & dataloader -----------------
    ds_train = WildfirePatchDataset(df_train, augment=True)
    ds_val   = WildfirePatchDataset(df_val,   augment=False)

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
        "Số patch: train=%d, val=%d | batch_train=%d, batch_val=%d",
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
    logger.info("Best F1 val: %.4f", result.get("best_f1", -1.0))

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
