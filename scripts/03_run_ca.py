#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import optuna
import torch
import rasterio
import pandas as pd  # dùng khi chạy nhiều cụm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from configs.config import (  # noqa: E402
    MODELS_ROOT,
    PREP_ROOT,
    DEVICE,
    BAND_FIRE,
    CLUSTER_SPLIT_CSV,  # <== thêm giống 02_train_ft
)
from src.ca.evolution import (  # noqa: E402
    CAParams,
    run_ca_simulation,
    evaluate_ca_against_observation,
    UNBURNED,
    BURNING,
)
from src.models.ft_transformer import FtModelConfig, build_ft_model  # noqa: E402
from src.data.transforms import normalize_raster_01  # noqa: E402
from src.data.processing import (  # noqa: E402
    load_event_split,
    _find_tif_paths_for_event,
)
from src.utils.logger import setup_logger  # noqa: E402


# =====================================================================
#  CLI
# =====================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Tối ưu CA với Ft-map bằng Optuna.\n"
            "- Nếu truyền --cluster-id: chạy 1 cụm.\n"
            "- Nếu KHÔNG truyền --cluster-id: chạy TẤT CẢ cụm có split='train' (hoặc theo --split)."
        )
    )
    p.add_argument(
        "--cluster-id",
        type=int,
        default=None,
        help="Chỉ số cụm (cluster_id). Bỏ trống để chạy tất cả cụm.",
    )
    p.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "val", "test"],
        help="Dùng các event thuộc split này trong cụm (mặc định: train).",
    )
    p.add_argument(
        "--wind-dir",
        type=float,
        default=0.0,
        help="Hướng gió (độ, 0 = Bắc).",
    )
    p.add_argument(
        "--n-trials",
        type=int,
        default=30,
        help="Số trial Optuna.",
    )
    p.add_argument(
        "--max-events",
        type=int,
        default=None,
        help="Giới hạn số event trong cụm để train CA (None = dùng tất cả).",
    )
    return p.parse_args()


# =====================================================================
#  MODEL / ENV-FACTOR
# =====================================================================

def ft_ckpt_path_for_cluster(cluster_id: int) -> Path:
    """Trả về đường dẫn checkpoint Ft cho cụm."""
    ckpt_dir = MODELS_ROOT / "ft_transformer" / f"cluster_{cluster_id:03d}"
    return ckpt_dir / "best_ft_transformer.pt"


def load_ft_model_for_cluster(cluster_id: int, n_bands: int) -> torch.nn.Module:
    """
    Load Ft-Transformer tốt nhất cho 1 cụm.
    (Giờ sẽ chỉ dùng nếu checkpoint tồn tại, còn check tồn tại làm ngoài.)
    """
    ckpt_path = ft_ckpt_path_for_cluster(cluster_id)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint Ft cho cluster {cluster_id}: {ckpt_path}"
        )

    cfg = FtModelConfig(in_channels=n_bands)
    model = build_ft_model(cfg).to(DEVICE)

    state = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(state["model"])
    model.eval()
    return model


def build_env_factor_from_tif(
    tif_path: Path,
    model: torch.nn.Module,
) -> np.ndarray:
    """
    Tính Ft-map toàn ảnh từ 1 snapshot .tif.

    - Đọc (C, H, W) → normalize.
    - Trượt patch KxK, dự đoán Ft cho tâm patch.
    - env_factor: (H, W), những pixel biên (không đủ patch) giữ 0.
    """
    from configs.config import PATCH_SIZE, N_BANDS

    with rasterio.open(tif_path) as ds:
        arr = ds.read().astype(np.float32)  # (C, H, W)

    arr = normalize_raster_01(arr)
    c, h, w = arr.shape

    assert (
        c == N_BANDS
    ), f"Số band ({c}) không khớp N_BANDS ({N_BANDS}) cho {tif_path}"

    env = np.zeros((h, w), dtype=np.float32)

    half = PATCH_SIZE // 2
    model.eval()

    with torch.no_grad():
        for r in range(half, h - (PATCH_SIZE - half)):
            patches = []
            cols = []
            for c_idx in range(half, w - (PATCH_SIZE - half)):
                r0 = r - half
                r1 = r0 + PATCH_SIZE
                c0 = c_idx - half
                c1 = c0 + PATCH_SIZE
                p = arr[:, r0:r1, c0:c1]
                patches.append(p)
                cols.append(c_idx)

            if not patches:
                continue

            x = torch.from_numpy(np.stack(patches, axis=0)).to(DEVICE)
            logits = model(x)
            probs = torch.sigmoid(logits).cpu().numpy().astype(np.float32)
            env[r, cols] = probs[:, 0] if probs.ndim == 2 else probs.ravel()

    return env


# =====================================================================
#  HÀM CHẠY CA CHO 1 CỤM
# =====================================================================

def run_ca_for_one_cluster(
    cluster_id: int,
    split: str,
    wind_dir: float,
    n_trials: int,
    max_events: int | None = None,
) -> None:
    """
    Tối ưu CA cho đúng 1 cluster.

    - Kiểm tra đã có Ft checkpoint cho cụm chưa.
    - Nếu chưa có => log + return.
    """
    # Thư mục log riêng cho cụm
    log_dir = PREP_ROOT / "ca_optuna_logs" / f"cluster_{cluster_id:03d}"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(f"ca_cluster_{cluster_id}", log_dir, "run_ca.log")

    logger.info("=== Tối ưu CA cho cluster %d (split=%s) ===", cluster_id, split)

    # ----------------- kiểm tra Ft đã train chưa -----------------
    ckpt_path = ft_ckpt_path_for_cluster(cluster_id)
    if not ckpt_path.exists():
        logger.error(
            "Chưa có Ft checkpoint cho cluster %d. "
            "Hãy train Ft trước (02_train_ft.py). Bỏ qua CA cho cụm này. Path: %s",
            cluster_id,
            ckpt_path.as_posix(),
        )
        return

    # ----------------- đọc event-split & chọn event của cụm -----------------
    df_split = load_event_split()
    df_sub = df_split[
        (df_split["cluster_id"] == cluster_id)
        & (df_split["split"] == split)
    ]

    if df_sub.empty:
        logger.error(
            "Không có event nào cho cluster %d split %s.",
            cluster_id,
            split,
        )
        return

    has_tif_relpath = "tif_relpath" in df_split.columns

    # Lấy danh sách event và cặp (tif_init, tif_final)
    events: List[Dict[str, Any]] = []
    for _, row in df_sub.iterrows():
        event_key = row.get("event_key")
        tif_paths = _find_tif_paths_for_event(row, has_tif_relpath, logger)
        if not tif_paths:
            logger.warning(
                "[%s] Không tìm thấy .tif nào, bỏ qua event này.",
                str(event_key),
            )
            continue

        tif_paths = sorted([Path(p) for p in tif_paths])
        tif_init = tif_paths[0]
        tif_final = tif_paths[-1]

        events.append(
            {
                "event_key": event_key,
                "tif_init": tif_init,
                "tif_final": tif_final,
            }
        )

        if max_events is not None and len(events) >= max_events:
            break

    if not events:
        logger.error(
            "Không tìm được event hợp lệ (có .tif) cho cluster %d split %s.",
            cluster_id,
            split,
        )
        return

    logger.info(
        "Số event dùng để train CA cho cluster %d: %d",
        cluster_id,
        len(events),
    )

    # ----------------- load Ft-model -----------------
    # Dùng 1 event bất kỳ để xác định n_bands
    with rasterio.open(events[0]["tif_init"]) as ds0:
        n_bands = ds0.count

    try:
        model_ft = load_ft_model_for_cluster(cluster_id, n_bands=n_bands)
    except FileNotFoundError as e:
        logger.error(
            "Không load được Ft model cho cluster %d mặc dù đã check checkpoint. Lỗi: %s",
            cluster_id,
            str(e),
        )
        return

    # ----------------- tiền xử lý: env_factor, init_state, obs_burn_mask -----------------
    event_data: List[Dict[str, Any]] = []

    for ev in events:
        ek = ev["event_key"]
        tif_init = ev["tif_init"]
        tif_final = ev["tif_final"]

        logger.info(
            "[%s] Tính env_factor từ %s, burn mask từ %s",
            ek,
            tif_init.name,
            tif_final.name,
        )

        # Ft-map từ snapshot đầu
        env_factor = build_env_factor_from_tif(tif_init, model_ft)

        # Trạng thái cháy ban đầu: band fire ở snapshot đầu
        with rasterio.open(tif_init) as ds_init:
            fire_init = ds_init.read(BAND_FIRE).astype(np.float32)

        # Burn mask quan sát cuối: band fire của snapshot cuối
        with rasterio.open(tif_final) as ds_final:
            fire_final = ds_final.read(BAND_FIRE).astype(np.float32)

        obs_burn_mask = (fire_final > 0).astype(np.int32)

        # Init state cho CA
        init_state = np.full_like(obs_burn_mask, UNBURNED, dtype=np.int8)
        init_state[fire_init > 0] = BURNING

        if env_factor.shape != obs_burn_mask.shape:
            logger.warning(
                "[%s] Kích thước env_factor %s khác burn_mask %s, bỏ qua.",
                ek,
                env_factor.shape,
                obs_burn_mask.shape,
            )
            continue

        event_data.append(
            {
                "event_key": ek,
                "env_factor": env_factor,
                "init_state": init_state,
                "obs_burn_mask": obs_burn_mask,
            }
        )

    if not event_data:
        logger.error(
            "Không còn event nào hợp lệ sau bước chuẩn bị env_factor/init_state."
        )
        return

    logger.info("Số event hợp lệ cuối cùng: %d", len(event_data))

    # ----------------- Optuna tối ưu theta, alpha_ra, n_steps -----------------
    def objective(trial: optuna.Trial) -> float:
        theta = trial.suggest_float("theta", 0.5, 0.99)
        alpha_ra = trial.suggest_float("alpha_ra", 0.5, 3.0)
        n_steps = trial.suggest_int("n_steps", 10, 60)

        params = CAParams(theta=theta, alpha_ra=alpha_ra, n_steps=n_steps)

        ious = []
        metrics_all: List[Dict[str, float]] = []

        for ev in event_data:
            final_state = run_ca_simulation(
                init_state=ev["init_state"],
                env_factor=ev["env_factor"],
                params=params,
                wind_dir_deg=wind_dir,
                random_seed=trial.number + 123,
                return_trajectory=False,
            )
            metrics = evaluate_ca_against_observation(
                final_state,
                ev["obs_burn_mask"],
            )
            metrics_all.append(metrics)
            ious.append(metrics.get("iou", 0.0))

        mean_iou = float(np.mean(ious)) if ious else 0.0
        trial.set_user_attr("metrics_all", metrics_all)
        return mean_iou

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)

    best_trial = study.best_trial
    logger.info(
        "Best trial (cluster %d): IoU=%.4f | theta=%.3f alpha_ra=%.3f n_steps=%d",
        cluster_id,
        best_trial.value,
        best_trial.params["theta"],
        best_trial.params["alpha_ra"],
        best_trial.params["n_steps"],
    )

    logger.info(
        "Best trial metrics (per-event): %s",
        best_trial.user_attrs.get("metrics_all", {}),
    )

    # Lưu tham số CA tốt nhất
    out_json = log_dir / "best_ca_params.json"
    result = {
        "cluster_id": cluster_id,
        "split": split,
        "n_trials": n_trials,
        "best_value": best_trial.value,
        "best_params": best_trial.params,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    logger.info("Đã lưu tham số CA tốt nhất: %s", out_json.as_posix())


# =====================================================================
#  MAIN: 1 CỤM HOẶC TẤT CẢ CỤM
# =====================================================================

def main() -> None:
    args = parse_args()

    if args.cluster_id is not None:
        # --- Chạy CA cho 1 cụm được chỉ định ---
        run_ca_for_one_cluster(
            cluster_id=args.cluster_id,
            split=args.split,
            wind_dir=args.wind_dir,
            n_trials=args.n_trials,
            max_events=args.max_events,
        )
        return

    # --- Không truyền cluster-id -> chạy tất cả cụm có split=args.split ---
    root_log_dir = PREP_ROOT / "ca_optuna_logs"
    root_log_dir.mkdir(parents=True, exist_ok=True)
    root_logger = setup_logger("ca_all_clusters", root_log_dir, "ca_all_clusters.log")

    root_logger.info(
        "Không truyền --cluster-id → chạy tất cả cụm có split='%s' trong %s.",
        args.split,
        CLUSTER_SPLIT_CSV,
    )

    df_split = pd.read_csv(CLUSTER_SPLIT_CSV)
    # cột có thể là 'cluster_id' hoặc 'cluster'; mình ưu tiên 'cluster_id'
    if "cluster_id" in df_split.columns:
        col_cluster = "cluster_id"
    elif "cluster" in df_split.columns:
        col_cluster = "cluster"
    else:
        root_logger.error(
            "CLUSTER_SPLIT_CSV không có cột 'cluster_id' hoặc 'cluster'. Cột có: %s",
            df_split.columns.tolist(),
        )
        return

    train_clusters = (
        df_split[df_split["split"] == args.split][col_cluster]
        .dropna()
        .unique()
        .tolist()
    )
    train_clusters = sorted(int(c) for c in train_clusters)

    root_logger.info("Danh sách cụm sẽ chạy CA (split=%s): %s", args.split, train_clusters)

    for cid in train_clusters:
        root_logger.info("----- BẮT ĐẦU CA CLUSTER %d -----", cid)
        try:
            run_ca_for_one_cluster(
                cluster_id=cid,
                split=args.split,
                wind_dir=args.wind_dir,
                n_trials=args.n_trials,
                max_events=args.max_events,
            )
            root_logger.info("----- HOÀN THÀNH CA CLUSTER %d -----", cid)
        except Exception as e:
            root_logger.exception(
                "Lỗi khi tối ưu CA cho cluster %d, bỏ qua cụm này. Error: %s",
                cid,
                e,
            )

    root_logger.info("=== ĐÃ CHẠY XONG CA CHO TẤT CẢ CỤM split='%s' ===", args.split)


if __name__ == "__main__":
    main()
