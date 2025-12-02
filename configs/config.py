#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Global config cho Wildfire – Ft-Transformer + Transformer-CA (version 13).

Dùng chung cho:
    - src/data/*
    - src/models/*
    - src/engine/*
    - src/ca/*
    - scripts/*.py
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch

# ==============================
#  ĐƯỜNG DẪN CHUNG
# ==============================
THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parents[1]   # /configs/.. -> project root

DATA_ROOT = PROJECT_ROOT / "data"
RAW_ROOT  = DATA_ROOT / "WildfireSpreadTS"   # chỗ để .tif gốc
PREP_ROOT = DATA_ROOT / "prepared"           # chỗ để CSV, patch_index, env_factor,...

# ==============================
#  PHIÊN BẢN / EXP
# ==============================
VERSION  = "v13"
# Tên experiment dựa trên VERSION: v13 -> exp13
EXP_NAME = f"exp{VERSION.lstrip('v')}"       # "exp13"

# TẤT CẢ output (model, log, hình, json, ...) của Ft / CA
# sẽ nằm dưới: PROJECT_ROOT / outputs / exp13
OUT_ROOT    = PROJECT_ROOT / "outputs/ca_transformer_by_cluster" / EXP_NAME
MODELS_ROOT = OUT_ROOT / "checkpoints"
LOG_ROOT    = OUT_ROOT / "logs"

# đảm bảo thư mục tồn tại (không lỗi khi import)
OUT_ROOT.mkdir(parents=True, exist_ok=True)
MODELS_ROOT.mkdir(parents=True, exist_ok=True)
LOG_ROOT.mkdir(parents=True, exist_ok=True)

# ==============================
#  ĐƯỜNG DẪN SPLIT / CLUSTER
# ==============================
# File JSON tổng hợp (như trước, nếu code đang dùng)
EVENT_SPLIT_JSON = Path(
    "/home/hungvu/code/khanh/wildfire-gnn/outputs/data_visual/data_understanding_wildfirets.json"
)

# Bảng split theo CLUSTER (cluster_id, split)
CLUSTER_SPLIT_CSV = Path(
    "/home/hungvu/code/khanh/wildfire-gnn/outputs/data_visual/cluster_splits/cluster_train_test_split.csv"
)

# Bảng split theo EVENT (event_key, cluster_id, split)
EVENT_CLUSTER_SPLIT_CSV = Path(
    "/home/hungvu/code/khanh/wildfire-gnn/outputs/data_visual/cluster_splits/event_cluster_train_test_split.csv"
)

# ==============================
#  CẤU HÌNH CHUNG
# ==============================

# Thiết bị
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Seed mặc định
SEED = 42

# Dữ liệu raster
PATCH_SIZE = 25        # K x K
N_BANDS    = 23        # số kênh input (22 bands + 1 band active_fire)
BAND_FIRE  = 22        # band active_fire

# Sampling / patch index
NEG_PER_POS_PATCH     = 5.0         # nếu muốn undersample neg, set float, ví dụ 3.0
MAX_PATCH_PER_CLUSTER = 300_000     # nếu muốn giới hạn tổng patch/cluster

# DataLoader
BATCH_SIZE  = 64
NUM_WORKERS = 4
PIN_MEMORY  = True

# HYPER-PARAM Ft-Transformer
FT_HIDDEN_DIM   = 128
FT_NUM_LAYERS   = 4
FT_NUM_HEADS    = 8
FT_DROPOUT      = 0.1
FT_LR           = 1e-4
FT_WEIGHT_DECAY = 1e-5
FT_MAX_EPOCHS   = 50
FT_PATIENCE     = 8
FT_GRAD_CLIP    = 1.0

# CA PARAM + OPTUNA
CA_N_STEPS_DEFAULT  = 30
CA_ALPHA_RA_DEFAULT = 1.5
CA_THETA_DEFAULT    = 0.85    # gợi ý từ paper quét threshold 0.5–1.0
CA_PARAM_RANGES = {
    "theta":    (0.5, 0.99),
    "alpha_ra": (0.5, 3.0),
    "n_steps":  (10, 60),
}

# WandB (nếu dùng)
WANDB_PROJECT = "wildfire_ca_clusters_v13"
WANDB_ENTITY  = None
WANDB_MODE    = os.getenv("WANDB_MODE", "disabled")  # "online" / "offline" / "disabled"

os.environ["WANDB_PROJECT"] = WANDB_PROJECT
os.environ["WANDB_MODE"]    = WANDB_MODE
os.environ["WANDB_CONSOLE"] = "off"


# ==============================
#  HÀM TIỆN ÍCH
# ==============================
def seed_everything(seed: int = SEED) -> None:
    """
    Cố định random seed cho:
        - Python random
        - NumPy
        - PyTorch (CPU + CUDA)
    Giúp tái lập (reproducible) kết quả.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Đảm bảo deterministic cho một số backend
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


__all__ = [
    "PROJECT_ROOT",
    "DATA_ROOT",
    "RAW_ROOT",
    "PREP_ROOT",
    "MODELS_ROOT",
    "LOG_ROOT",
    "OUT_ROOT",
    "EVENT_SPLIT_JSON",
    "CLUSTER_SPLIT_CSV",
    "EVENT_CLUSTER_SPLIT_CSV",
    "DEVICE",
    "SEED",
    "PATCH_SIZE",
    "N_BANDS",
    "BAND_FIRE",
    "NEG_PER_POS_PATCH",
    "MAX_PATCH_PER_CLUSTER",
    "BATCH_SIZE",
    "NUM_WORKERS",
    "PIN_MEMORY",
    "FT_HIDDEN_DIM",
    "FT_NUM_LAYERS",
    "FT_NUM_HEADS",
    "FT_DROPOUT",
    "FT_LR",
    "FT_WEIGHT_DECAY",
    "FT_MAX_EPOCHS",
    "FT_PATIENCE",
    "FT_GRAD_CLIP",
    "CA_N_STEPS_DEFAULT",
    "CA_ALPHA_RA_DEFAULT",
    "CA_THETA_DEFAULT",
    "CA_PARAM_RANGES",
    "VERSION",
    "EXP_NAME",
    "seed_everything",
]
