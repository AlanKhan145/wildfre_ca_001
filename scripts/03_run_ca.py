#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
scripts/03_run_ca.py

Tối ưu tham số CA (theta, alpha_ra, n_steps) cho từng cụm (cluster) bằng Optuna,
dùng Ft-map làm env_factor.

BẢN SỬA:
- Thay vì chỉ dùng 2 file (tif_init, tif_final) cho mỗi event,
  ta dùng TOÀN BỘ chuỗi .tif của event khi tối ưu CA:
    + env_factor + init_state lấy từ snapshot đầu tiên.
    + obs_seq: danh sách burn_mask từ TẤT CẢ các snapshot (t1, t2, ..., tT).
    + CA chạy với return_trajectory=True, đánh giá IoU tại nhiều mốc
      tương ứng obs_seq và lấy IoU trung bình theo thời gian/event.

- Nếu truyền --cluster-id: chạy 1 cụm.
- Nếu KHÔNG truyền --cluster-id: chạy TẤT CẢ cụm có split=args.split trong CLUSTER_SPLIT_CSV.

Log & output (version 12):
- Tất cả sẽ nằm trong: OUT_ROOT / logs / ca / cluster_xxx
  ví dụ: outputs/ca_transformer_by_cluster/exp12/logs/ca/cluster_000/
    - run_ca.log
    - best_ca_params.json
    - best_trial_metrics.csv
    - optuna_trials.csv

Ngoài ra:
- Log thêm toàn bộ quá trình tối ưu CA lên WandB:
    + Mỗi cluster = 1 run riêng (ca_cluster_xxx_split_yyy)
    + Mỗi trial Optuna được log: theta, alpha_ra, n_steps, mean_iou
    + best_iou và best_params lưu vào run.summary
"""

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
import wandb  # <=== thêm WandB

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from configs.config import (  # noqa: E402
    MODELS_ROOT,
    DEVICE,
    BAND_FIRE,
    CLUSTER_SPLIT_CSV,
    LOG_ROOT,
    WANDB_PROJECT,
    WANDB_ENTITY,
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
    Tính Ft-map TOÀN ẢNH từ 1 snapshot .tif.

    - Đọc (C, H, W) → normalize.
    - Trượt patch KxK, dự đoán Ft cho tâm patch.
    - env_factor: (H, W), những pixel biên (không đủ patch) giữ 0.

    KHÔNG còn cắt ROI như train Ft nữa → dùng full image cho CA.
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
            # logits shape: (B,) hoặc (B,1)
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

    SO VỚI BẢN CŨ:
    - Thay vì mỗi event chỉ dùng (tif_init, tif_final),
      giờ dùng TOÀN BỘ danh sách .tif (chuỗi thời gian) của event.
    """
    # Thư mục log riêng cho cụm (dựa vào LOG_ROOT v12)
    ca_root_log = LOG_ROOT / "ca"
    log_dir = ca_root_log / f"cluster_{cluster_id:03d}"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(f"ca_cluster_{cluster_id}", log_dir, "run_ca.log")

    logger.info("=== Tối ưu CA cho cluster %d (split=%s) ===", cluster_id, split)

    # ----------------- khởi tạo WandB run cho cụm này -----------------
    wandb_run = None
    try:
        run_name = f"ca_cluster_{cluster_id:03d}_{split}"
        wandb_run = wandb.init(
            project=WANDB_PROJECT,
            entity=WANDB_ENTITY,
            name=run_name,
            group=f"ca_optuna_{split}",
            config={
                "cluster_id": cluster_id,
                "split": split,
                "wind_dir": wind_dir,
                "n_trials": n_trials,
                "max_events": max_events,
            },
        )
    except Exception as e:
        logger.warning("Không khởi tạo được WandB run: %s", str(e))
        wandb_run = None

    # ----------------- kiểm tra Ft đã train chưa -----------------
    ckpt_path = ft_ckpt_path_for_cluster(cluster_id)
    if not ckpt_path.exists():
        logger.error(
            "Chưa có Ft checkpoint cho cluster %d. "
            "Hãy train Ft trước (02_train_ft.py). Bỏ qua CA cho cụm này. Path: %s",
            cluster_id,
            ckpt_path.as_posix(),
        )
        if wandb_run is not None:
            wandb_run.finish()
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
        if wandb_run is not None:
            wandb_run.finish()
        return

    has_tif_relpath = "tif_relpath" in df_split.columns

    # Lấy danh sách event và TOÀN BỘ chuỗi .tif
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

        # cần ít nhất 2 snapshot để nhìn thấy lan truyền
        if len(tif_paths) < 2:
            logger.warning(
                "[%s] Số snapshot < 2 (len=%d), bỏ qua event này.",
                str(event_key),
                len(tif_paths),
            )
            continue

        events.append(
            {
                "event_key": event_key,
                "tif_paths": tif_paths,  # TOÀN BỘ file
            }
        )

        if max_events is not None and len(events) >= max_events:
            break

    if not events:
        logger.error(
            "Không tìm được event hợp lệ (có >=2 .tif) cho cluster %d split %s.",
            cluster_id,
            split,
        )
        if wandb_run is not None:
            wandb_run.finish()
        return

    logger.info(
        "Số event dùng để train CA cho cluster %d: %d",
        cluster_id,
        len(events),
    )
    if wandb_run is not None:
        wandb_run.config.update({"n_events": len(events)}, allow_val_change=True)

    # ----------------- load Ft-model -----------------
    # Dùng 1 snapshot bất kỳ để xác định n_bands
    with rasterio.open(events[0]["tif_paths"][0]) as ds0:
        n_bands = ds0.count

    try:
        model_ft = load_ft_model_for_cluster(cluster_id, n_bands=n_bands)
    except FileNotFoundError as e:
        logger.error(
            "Không load được Ft model cho cluster %d mặc dù đã check checkpoint. Lỗi: %s",
            cluster_id,
            str(e),
        )
        if wandb_run is not None:
            wandb_run.finish()
        return

    # ----------------- tiền xử lý: env_factor, init_state, obs_seq -----------------
    event_data: List[Dict[str, Any]] = []

    for ev in events:
        ek = ev["event_key"]
        tif_paths: List[Path] = ev["tif_paths"]

        tif_init = tif_paths[0]   # dùng snapshot đầu cho env_factor + init_state

        logger.info(
            "[%s] Tính env_factor từ %s, và burn mask từ TOÀN BỘ %d snapshot.",
            ek,
            tif_init.name,
            len(tif_paths),
        )

        # Ft-map từ snapshot đầu
        env_factor = build_env_factor_from_tif(tif_init, model_ft)

        # Trạng thái cháy ban đầu: band fire ở snapshot đầu
        with rasterio.open(tif_init) as ds_init:
            fire_init = ds_init.read(BAND_FIRE).astype(np.float32)

        # Chuỗi burn mask quan sát (ground truth) từ toàn bộ file
        obs_seq: List[np.ndarray] = []
        for tif_p in tif_paths:
            with rasterio.open(tif_p) as ds:
                fire_band = ds.read(BAND_FIRE).astype(np.float32)
            burn_mask = (fire_band > 0).astype(np.int32)
            obs_seq.append(burn_mask)

        # Init state cho CA
        obs_burn_mask_0 = obs_seq[0]
        init_state = np.full_like(obs_burn_mask_0, UNBURNED, dtype=np.int8)
        init_state[fire_init > 0] = BURNING

        if env_factor.shape != obs_burn_mask_0.shape:
            logger.warning(
                "[%s] Kích thước env_factor %s khác burn_mask %s, bỏ qua event.",
                ek,
                env_factor.shape,
                obs_burn_mask_0.shape,
            )
            continue

        event_data.append(
            {
                "event_key": ek,
                "env_factor": env_factor,
                "init_state": init_state,
                "obs_seq": obs_seq,  # LIST burn mask cho toàn bộ chuỗi
            }
        )

    if not event_data:
        logger.error(
            "Không còn event nào hợp lệ sau bước chuẩn bị env_factor/init_state/obs_seq."
        )
        if wandb_run is not None:
            wandb_run.finish()
        return

    logger.info("Số event hợp lệ cuối cùng: %d", len(event_data))
    if wandb_run is not None:
        wandb_run.config.update({"n_events_valid": len(event_data)}, allow_val_change=True)

    # ----------------- Optuna tối ưu theta, alpha_ra, n_steps -----------------
    def objective(trial: optuna.Trial) -> float:
        theta = trial.suggest_float("theta", 0.5, 0.99)
        alpha_ra = trial.suggest_float("alpha_ra", 0.5, 3.0)
        n_steps = trial.suggest_int("n_steps", 10, 60)

        params = CAParams(theta=theta, alpha_ra=alpha_ra, n_steps=n_steps)

        event_scores: List[float] = []
        metrics_all: List[Dict[str, Any]] = []

        for ev in event_data:
            obs_seq: List[np.ndarray] = ev["obs_seq"]
            T = len(obs_seq)

            # Chạy CA, lấy toàn bộ quỹ đạo
            traj = run_ca_simulation(
                init_state=ev["init_state"],
                env_factor=ev["env_factor"],
                params=params,
                wind_dir_deg=wind_dir,
                random_seed=trial.number + 123,
                return_trajectory=True,
            )
            # traj: list length = n_steps + 1

            # Map T mốc thời gian quan sát vào quỹ đạo CA
            # (chỉ số nguyên, từ 0..len(traj)-1)
            idxs = np.linspace(
                0,
                len(traj) - 1,
                num=T,
                dtype=int,
            )

            ious_t: List[float] = []

            for t_idx, obs_mask in zip(idxs, obs_seq):
                sim_state = traj[t_idx]
                metrics_t = evaluate_ca_against_observation(
                    sim_state,
                    obs_mask,
                )
                ious_t.append(metrics_t.get("iou", 0.0))

            # Điểm của event = IoU trung bình theo chuỗi
            mean_iou_seq = float(np.mean(ious_t)) if ious_t else 0.0
            event_scores.append(mean_iou_seq)

            # Thêm metrics cho event (lưu final + mean_seq để inspect)
            final_state = traj[idxs[-1]]
            final_metrics = evaluate_ca_against_observation(
                final_state,
                obs_seq[-1],
            )

            metrics_event: Dict[str, Any] = {
                "event_key": str(ev["event_key"]),
                "mean_iou_seq": mean_iou_seq,
            }
            # ghép thêm các metric cuối cùng (IoU, F1, ...)
            for k, v in final_metrics.items():
                metrics_event[f"final_{k}"] = float(v)

            metrics_all.append(metrics_event)

        mean_iou = float(np.mean(event_scores)) if event_scores else 0.0
        trial.set_user_attr("metrics_all", metrics_all)

        # Log lên WandB mỗi trial
        if wandb_run is not None:
            wandb.log(
                {
                    "trial": trial.number,
                    "theta": theta,
                    "alpha_ra": alpha_ra,
                    "n_steps": n_steps,
                    "mean_iou": mean_iou,
                }
            )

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

    best_metrics = best_trial.user_attrs.get("metrics_all", [])
    logger.info("Best trial metrics (per-event): %s", best_metrics)

    # ----------------- LƯU LOG / KẾT QUẢ RA FILE -----------------

    # 1) best_ca_params.json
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

    # 2) best_trial_metrics.csv – IoU, F1,... cho từng event
    if best_metrics:
        df_best_metrics = pd.DataFrame(best_metrics)
        best_metrics_csv = log_dir / "best_trial_metrics.csv"
        df_best_metrics.to_csv(best_metrics_csv, index=False)
        logger.info(
            "Đã lưu chi tiết metrics của best trial cho từng event: %s",
            best_metrics_csv.as_posix(),
        )

    # 3) optuna_trials.csv – log toàn bộ trial (value + params)
    trials_rows: List[Dict[str, Any]] = []
    for t in study.trials:
        row = {
            "trial_number": t.number,
            "value": t.value,
            "state": str(t.state),
        }
        for k, v in t.params.items():
            row[f"param_{k}"] = v
        trials_rows.append(row)

    df_trials = None
    if trials_rows:
        df_trials = pd.DataFrame(trials_rows)
        trials_csv = log_dir / "optuna_trials.csv"
        df_trials.to_csv(trials_csv, index=False)
        logger.info(
            "Đã lưu log toàn bộ trial Optuna: %s",
            trials_csv.as_posix(),
        )

    # ----------------- cập nhật summary lên WandB -----------------
    if wandb_run is not None:
        try:
            wandb_run.summary["best_iou"] = best_trial.value
            for k, v in best_trial.params.items():
                wandb_run.summary[f"best_{k}"] = v
            wandb_run.summary["n_trials"] = len(study.trials)
            wandb_run.summary["n_events_valid"] = len(event_data)

            if df_trials is not None:
                table = wandb.Table(dataframe=df_trials)
                wandb_run.log({"optuna_trials": table})
        finally:
            wandb_run.finish()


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
    ca_root_log = LOG_ROOT / "ca"
    ca_root_log.mkdir(parents=True, exist_ok=True)
    root_logger = setup_logger("ca_all_clusters", ca_root_log, "ca_all_clusters.log")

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
