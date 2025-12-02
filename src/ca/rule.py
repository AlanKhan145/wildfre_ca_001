# src/ca/rule.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from src.utils.metrics import f2_binary, iou_binary


# Trạng thái ô (đơn giản hoá theo Zhou et al. 2025) 
STATE_UNBURNED = 0
STATE_BURNING = 1
STATE_BURNED = 2
STATE_NONFLAMMABLE = 3


@dataclass
class CAParams:
    """
    Tham số CA:
    - theta_ft: ngưỡng dựa trên Ft_map (base ignition prob)
    - w_ft, w_slope, w_wind: trọng số trong logistic cho xác suất ignition
    - theta_ca: ngưỡng cuối để quyết định cell cháy (có thể tối ưu bằng Optuna)
    """

    theta_ft: float = 0.5
    w_ft: float = 2.0
    w_slope: float = 0.5
    w_wind: float = 1.0
    theta_ca: float = 0.5


def compute_ignite_probability(
    ft_map: np.ndarray,
    slope_norm: np.ndarray,
    wind_align: np.ndarray,
    params: CAParams,
) -> np.ndarray:
    """
    ignition probability ~ sigmoid( w_ft * (ft_map - theta_ft) + w_slope * slope + w_wind * wind_align )

    - ft_map: [H, W] xác suất cháy từ Ft-Transformer (0..1)
    - slope_norm: [H, W] dốc đã chuẩn hoá 0..1
    - wind_align: [H, W] cos góc giữa hướng gió và hướng lan truyền (0..1)
    """
    z = (
        params.w_ft * (ft_map - params.theta_ft)
        + params.w_slope * slope_norm
        + params.w_wind * wind_align
    )
    p = 1.0 / (1.0 + np.exp(-z))
    return p


def step_ca(
    state: np.ndarray,
    ignite_prob: np.ndarray,
    params: CAParams,
) -> np.ndarray:
    """
    Một bước CA với luật:
    - Burning -> Burned
    - Burned -> Burned
    - Nonflammable -> Nonflammable
    - Unburned:
        + nếu có hàng xóm Burning
        + và ignite_prob >= theta_ca
        => trở thành Burning
    """
    H, W = state.shape
    new_state = state.copy()

    # Burning -> Burned
    new_state[state == STATE_BURNING] = STATE_BURNED

    # Unburned có hàng xóm Burning?
    burning = state == STATE_BURNING
    neigh_burning = np.zeros_like(burning, dtype=bool)

    # 8-neighborhood
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            shifted = np.zeros_like(burning)
            r_src = slice(max(0, -dr), min(H, H - dr))
            c_src = slice(max(0, -dc), min(W, W - dc))
            r_dst = slice(max(0, dr), min(H, H + dr))
            c_dst = slice(max(0, dc), min(W, W + dc))
            shifted[r_dst, c_dst] = burning[r_src, c_src]
            neigh_burning |= shifted

    # Điều kiện ignite
    cond = (
        (state == STATE_UNBURNED)
        & neigh_burning
        & (ignite_prob >= params.theta_ca)
    )
    new_state[cond] = STATE_BURNING

    return new_state


def run_ca(
    init_state: np.ndarray,
    ignite_prob: np.ndarray,
    params: CAParams,
    max_steps: int,
    stop_if_no_change: bool = True,
) -> np.ndarray:
    """
    Chạy CA nhiều bước cho đến khi:
    - không còn ô Burning
    - hoặc đạt max_steps.
    """
    state = init_state.copy()
    for _ in range(max_steps):
        prev = state.copy()
        state = step_ca(state, ignite_prob, params)
        if stop_if_no_change and np.array_equal(state, prev):
            break
        if not (state == STATE_BURNING).any():
            break
    return state


def evaluate_ca_simulation(
    final_state: np.ndarray,
    gt_burn_mask: np.ndarray,
) -> Dict[str, float]:
    """
    Đánh giá CA so với ground truth:
    - IoU
    - F2
    giống cách các paper đánh giá mô phỏng cháy. 
    """
    y_true = (gt_burn_mask > 0).astype(int).ravel()
    y_pred = ((final_state == STATE_BURNING) | (final_state == STATE_BURNED)).astype(int).ravel()

    iou = iou_binary(y_true, y_pred)
    f2 = f2_binary(y_true, y_pred)

    return {"iou": iou, "f2": f2}
