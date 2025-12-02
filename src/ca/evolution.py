#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy.signal import convolve2d

from src.utils.metrics import calculate_binary_metrics


# Trạng thái ô CA
UNBURNED = 0
BURNING = 1
BURNED_OUT = 2
NON_FLAMMABLE = 3


@dataclass
class CAParams:
    theta: float      # ngưỡng cháy Pt >= theta -> bốc cháy
    alpha_ra: float   # tham số nhiễu RA (Eq.6)
    n_steps: int      # số bước mô phỏng


def _build_wind_kernel(wind_dir_deg: float) -> np.ndarray:
    """
    Kernel 3x3 cho Moore neighbourhood, weight theo cos chênh lệch hướng gió.
    Dùng ý tưởng Eq.(5) về chiếu vector gió lên 8 hướng lân cận.
    """
    dirs_deg = np.array(
        [315, 0, 45,
         270,      90,
         225, 180, 135],
        dtype=np.float32,
    )
    theta = np.deg2rad(wind_dir_deg)
    base = np.deg2rad(dirs_deg)

    # cos(Δθ) >= 0 -> cùng hướng, <0 -> giảm ảnh hưởng
    weights = np.cos(theta - base)
    weights = np.maximum(weights, 0.0)

    kernel = np.zeros((3, 3), dtype=np.float32)
    kernel[0, 1] = weights[1]  # N
    kernel[1, 2] = weights[4]  # E
    kernel[2, 1] = weights[6]  # S
    kernel[1, 0] = weights[3]  # W

    kernel[0, 0] = weights[0]
    kernel[0, 2] = weights[2]
    kernel[2, 0] = weights[5]
    kernel[2, 2] = weights[7]

    if kernel.sum() <= 0:
        kernel[:, :] = 1.0

    return kernel / kernel.sum()


def _compute_Wt(
    burned_out_mask: np.ndarray,
    wind_kernel: np.ndarray,
) -> np.ndarray:
    """
    Wt(ij): hiệu ứng gió của hàng xóm lên ô (i,j), theo Eq.(5) (chuẩn hóa).
    """
    num = convolve2d(burned_out_mask.astype(np.float32), wind_kernel, mode="same", boundary="fill")
    den = convolve2d(np.ones_like(burned_out_mask, dtype=np.float32), wind_kernel, mode="same", boundary="fill")
    den[den == 0] = 1.0
    return num / den


def _compute_RA(shape: Tuple[int, int], alpha_ra: float, rng: np.random.Generator) -> np.ndarray:
    """
    RA = 1 + (-ln γ) / α, γ ~ U(0,1). (Eq.6)
    """
    gamma = rng.uniform(1e-6, 1.0, size=shape)
    ra = 1.0 + (-np.log(gamma)) / alpha_ra
    return ra.astype(np.float32)


def run_ca_simulation(
    init_state: np.ndarray,
    env_factor: np.ndarray,
    params: CAParams,
    wind_dir_deg: float,
    random_seed: int = 42,
    return_trajectory: bool = False,
) -> List[np.ndarray] | np.ndarray:
    """
    Chạy CA mô phỏng lan truyền cháy theo Transformer-CA:

        Ft(ij) : từ Ft-Transformer (env_factor)
        Wt(ij) : hiệu ứng gió + hàng xóm (Eq.5)
        RA     : nhiễu ngẫu nhiên (Eq.6)
        Pt(ij) = RA * Ft(ij) * Wt(ij) (Eq.7)
        Nếu ô đang UNBURNED và Pt >= theta -> BURNING.

    init_state: (H, W) int (0..3)
    env_factor: (H, W) float trong [0,1] (Ft)
    """
    assert init_state.shape == env_factor.shape
    h, w = init_state.shape

    state = init_state.astype(np.int8).copy()
    env = env_factor.astype(np.float32).clip(0.0, 1.0)

    wind_kernel = _build_wind_kernel(wind_dir_deg)
    rng = np.random.default_rng(random_seed)

    traj: List[np.ndarray] = [state.copy()]

    for _ in range(params.n_steps):
        burned_out_mask = state == BURNED_OUT
        Wt = _compute_Wt(burned_out_mask, wind_kernel)  # [0,1]

        RA = _compute_RA((h, w), params.alpha_ra, rng)

        Pt = RA * env * Wt  # (H, W)

        # Rule 1: burning -> burned_out
        next_state = state.copy()
        next_state[state == BURNING] = BURNED_OUT

        # Rule 2,3: nonflammable & burned_out giữ nguyên
        # Rule 4: unburned + Pt >= theta -> burning
        unburned_mask = state == UNBURNED
        ignite_mask = (Pt >= params.theta) & unburned_mask

        next_state[ignite_mask] = BURNING

        state = next_state

        if return_trajectory:
            traj.append(state.copy())

    return traj if return_trajectory else state


def evaluate_ca_against_observation(
    final_state: np.ndarray,
    obs_burn_mask: np.ndarray,
) -> dict:
    """
    Đánh giá CA dùng IoU / F1 trên vùng đã cháy cuối cùng.
    """
    sim_burn = (final_state == BURNED_OUT) | (final_state == BURNING)
    sim_burn = sim_burn.astype(np.int32)
    obs_burn = (obs_burn_mask > 0).astype(np.int32)

    metrics = calculate_binary_metrics(obs_burn, sim_burn, threshold=0.5)
    return metrics
